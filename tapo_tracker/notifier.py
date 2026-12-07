'''Non-blocking native desktop notifications when a target pet enters camera range.'''
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Callable, Optional, Sequence, Set, Tuple
from xml.sax.saxutils import escape

from .config import NotificationSettings
from .detectors import Detection

LOG = logging.getLogger(__name__)
DEFAULT_TITLE = 'Tapo Pet Tracker'
MAX_NOTIFICATIONS = 10 ** 9
QUEUE_POLL_SECONDS = 0.25
JOIN_TIMEOUT_SECONDS = 5.0
ALERT_BANNER_SECONDS = 6.0
NOTIFY_TIMEOUT_SECONDS = 8.0
WINDOWS_APP_ID = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'

_WINDOWS_TOAST_SCRIPT = (
    '[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null; '
    '[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null; '
    '$xml = New-Object Windows.Data.Xml.Dom.XmlDocument; '
    '$xml.LoadXml($env:TAPO_TOAST_XML); '
    '$toast = [Windows.UI.Notifications.ToastNotification]::new($xml); '
    '[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($env:TAPO_APP_ID).Show($toast)'
)

_WINDOWS_BALLOON_SCRIPT = (
    'Add-Type -AssemblyName System.Windows.Forms; '
    'Add-Type -AssemblyName System.Drawing; '
    '$icon = New-Object System.Windows.Forms.NotifyIcon; '
    '$icon.Icon = [System.Drawing.SystemIcons]::Information; '
    '$icon.BalloonTipTitle = $env:TAPO_NOTIFY_TITLE; '
    '$icon.BalloonTipText = $env:TAPO_NOTIFY_MSG; '
    '$icon.Visible = $true; '
    '$icon.ShowBalloonTip(5000); '
    'Start-Sleep -Milliseconds 5200; '
    '$icon.Dispose()'
)

NotificationItem = Tuple[str, str]


def _build_toast_xml(title: str, message: str, sound: bool) -> str:
    audio_xml = '' if sound else '<audio silent="true"/>'
    return (
        '<toast><visual><binding template="ToastGeneric">'
        f'<text>{escape(title)}</text>'
        f'<text>{escape(message)}</text>'
        f'</binding></visual>{audio_xml}</toast>'
    )


def _run_powershell(script: str, extra_env: dict) -> Tuple[bool, str]:
    env = os.environ.copy()
    env.update(extra_env)
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        result = subprocess.run(
            ['powershell.exe', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', script],
            env=env,
            capture_output=True,
            text=True,
            timeout=NOTIFY_TIMEOUT_SECONDS,
            creationflags=creationflags,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or '').strip() or f'exit code {result.returncode}'
        return False, detail
    return True, ''


def _play_windows_beep() -> None:
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
    except (ImportError, RuntimeError, OSError) as exc:
        LOG.debug('Windows beep unavailable: %s', exc)


def _send_windows_notification(title: str, message: str, sound: bool) -> bool:
    toast_xml = _build_toast_xml(title, message, sound)
    ok, err = _run_powershell(_WINDOWS_TOAST_SCRIPT, {'TAPO_TOAST_XML': toast_xml, 'TAPO_APP_ID': WINDOWS_APP_ID})
    if ok:
        return True
    LOG.warning('Windows toast notification failed (%s); trying balloon fallback', err)
    if sound:
        _play_windows_beep()
    ok, fallback_err = _run_powershell(
        _WINDOWS_BALLOON_SCRIPT,
        {'TAPO_NOTIFY_TITLE': title, 'TAPO_NOTIFY_MSG': message},
    )
    if not ok:
        LOG.error('Windows balloon notification failed: %s', fallback_err)
    return ok


def _send_macos_notification(title: str, message: str, sound: bool) -> bool:
    sound_clause = ' sound name "default"' if sound else ''
    script = (
        'on run argv\n'
        f'  display notification (item 2 of argv) with title (item 1 of argv){sound_clause}\n'
        'end run'
    )
    try:
        result = subprocess.run(
            ['osascript', '-e', script, title, message],
            capture_output=True,
            text=True,
            timeout=NOTIFY_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        LOG.error('macOS notification failed: %s', exc)
        return False
    if result.returncode != 0:
        LOG.error('macOS notification failed: %s', (result.stderr or '').strip())
        return False
    return True


def _send_linux_notification(title: str, message: str) -> bool:
    try:
        result = subprocess.run(
            ['notify-send', '--app-name', DEFAULT_TITLE, title, message],
            capture_output=True,
            text=True,
            timeout=NOTIFY_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        LOG.error('Linux notify-send failed: %s', exc)
        return False
    if result.returncode != 0:
        LOG.error('Linux notify-send failed: %s', (result.stderr or '').strip())
        return False
    return True


def send_desktop_notification(title: str, message: str, sound: bool = True) -> bool:
    '''Send a native desktop notification synchronously. Returns True on success.'''
    if not title or not message:
        raise ValueError('Notification title and message must not be empty')
    if sys.platform == 'win32':
        return _send_windows_notification(title, message, sound)
    if sys.platform == 'darwin':
        return _send_macos_notification(title, message, sound)
    return _send_linux_notification(title, message)


def _enqueue_latest(items: queue.Queue, item: NotificationItem) -> bool:
    if items.full():
        try:
            items.get_nowait()
        except queue.Empty:
            pass
    try:
        items.put_nowait(item)
        return True
    except queue.Full:
        LOG.warning('Notification queue full; dropping alert')
        return False


class PetNotifier:
    '''Detects when a configured pet enters camera range and dispatches desktop/camera alerts.'''

    def __init__(
        self,
        settings: NotificationSettings,
        on_alert: Optional[Callable[[], None]] = None,
    ) -> None:
        if not settings.enabled and not settings.camera_beep:
            raise ValueError('PetNotifier requires NOTIFY_ENABLED=true or CAMERA_BEEP_ENABLED=true')
        if not settings.classes:
            raise ValueError('Notification classes must not be empty')
        if settings.confirm_frames < 1:
            raise ValueError('confirm_frames must be >= 1')
        if settings.cooldown <= 0 or settings.absence_seconds <= 0:
            raise ValueError('cooldown and absence_seconds must be positive')
        if settings.camera_beep_interval < 0:
            raise ValueError('camera_beep_interval must be >= 0')
        self._settings = settings
        self._on_alert = on_alert
        self._classes: Set[str] = set(settings.classes)
        self._muted = threading.Event()
        self._beep_enabled = threading.Event()
        if settings.camera_beep and on_alert is not None:
            self._beep_enabled.set()
        self._stop = threading.Event()
        self._queue: queue.Queue = queue.Queue(maxsize=4)
        self._consecutive = 0
        self._in_view = False
        self._last_seen_at: Optional[float] = None
        self._last_notified_at: Optional[float] = None
        self._last_beep_at: Optional[float] = None
        self._banner_text = ''
        self._banner_until = 0.0
        self._thread = threading.Thread(target=self._worker, name='notifier', daemon=True)
        self._thread.start()
        LOG.info(
            'Alerts enabled for: %s (desktop=%s, camera_beep=%s, beep_interval=%.1fs, confirm=%d frames, absence=%.0fs, cooldown=%.0fs)',
            ', '.join(settings.classes),
            settings.enabled,
            self._beep_enabled.is_set(),
            settings.camera_beep_interval,
            settings.confirm_frames,
            settings.absence_seconds,
            settings.cooldown,
        )

    @property
    def status_label(self) -> str:
        state = 'MUTED' if self._muted.is_set() else 'ON'
        beep_tag = '+beep' if self._beep_enabled.is_set() else ''
        targets = ','.join(self._settings.classes)
        return f'Alerts: {state}{beep_tag} ({targets})'

    def alert_banner(self, now: Optional[float] = None) -> str:
        '''Return a short HUD alert message while recently triggered, else empty string.'''
        current = time.monotonic() if now is None else now
        return self._banner_text if current < self._banner_until else ''

    def toggle(self) -> None:
        '''Mute or unmute all alerts.'''
        if self._muted.is_set():
            self._muted.clear()
            LOG.info('Alerts unmuted')
        else:
            self._muted.set()
            LOG.info('Alerts muted')

    def toggle_camera_beep(self) -> None:
        '''Enable or disable the camera speaker beep independently of desktop notifications.'''
        if self._on_alert is None:
            LOG.warning('Camera beep unavailable (requires PTZ_PROTOCOL=pytapo or PTZ_CLOUD_PASSWORD)')
            return
        if self._beep_enabled.is_set():
            self._beep_enabled.clear()
            LOG.info('Camera beep disabled')
        else:
            self._beep_enabled.set()
            LOG.info('Camera beep enabled')

    def update(self, detections: Sequence[Detection], now: Optional[float] = None) -> bool:
        '''Update presence state with current detections. Returns True if an alert was queued.'''
        current = time.monotonic() if now is None else now
        matches = [d for d in detections if d.label in self._classes]
        if not matches:
            self._handle_absence(current)
            return False
        return self._handle_presence(matches, current)

    def _handle_absence(self, current: float) -> None:
        self._consecutive = 0
        if self._in_view and self._last_seen_at is not None:
            if current - self._last_seen_at >= self._settings.absence_seconds:
                self._in_view = False
                LOG.debug('Alert target absent for %.1fs; notification re-armed', self._settings.absence_seconds)

    def _refresh_banner(self, label: str, current: float) -> None:
        self._banner_text = f'ALERT: {label.upper()} IN RANGE'
        self._banner_until = current + ALERT_BANNER_SECONDS

    def _maybe_notify_desktop(self, best: Detection, current: float) -> bool:
        if not self._settings.enabled:
            return False
        if self._last_notified_at is not None:
            remaining = self._settings.cooldown - (current - self._last_notified_at)
            if remaining > 0:
                LOG.info('Target entered camera range (desktop alert cooldown %.0fs remaining)', remaining)
                return False
        message = f'{best.label.capitalize()} entered camera range ({best.confidence:.0%} confidence)'
        self._last_notified_at = current
        self._refresh_banner(best.label, current)
        LOG.info('Alert triggered: %s', message)
        return _enqueue_latest(self._queue, (DEFAULT_TITLE, message))

    def _should_beep(self, current: float, is_entry: bool) -> bool:
        if not self._beep_enabled.is_set() or self._on_alert is None:
            return False
        interval = self._settings.camera_beep_interval
        if interval == 0.0:
            if not is_entry:
                return False
            return self._last_beep_at is None or current - self._last_beep_at >= self._settings.cooldown
        return self._last_beep_at is None or current - self._last_beep_at >= interval

    def _maybe_trigger_beep(self, best: Detection, current: float, is_entry: bool) -> bool:
        if not self._should_beep(current, is_entry):
            return False
        self._last_beep_at = current
        self._refresh_banner(best.label, current)
        if is_entry:
            LOG.info(
                'Camera alarm triggered: %s entered camera range (%.0f%% confidence)',
                best.label.capitalize(),
                best.confidence * 100,
            )
        else:
            LOG.info(
                'Camera alarm repeating: %s still in camera range (%.0f%% confidence)',
                best.label.capitalize(),
                best.confidence * 100,
            )
        try:
            self._on_alert()
            return True
        except Exception as exc:
            LOG.warning('Camera beep callback failed: %s', exc)
            return False

    def _handle_presence(self, matches: Sequence[Detection], current: float) -> bool:
        self._last_seen_at = current
        self._consecutive += 1
        if self._consecutive < self._settings.confirm_frames:
            return False
        is_entry = not self._in_view
        self._in_view = True
        if self._muted.is_set():
            if is_entry:
                LOG.info('Target entered camera range, but notifications are muted')
            return False
        best = max(matches, key=lambda d: d.confidence)
        desktop_sent = self._maybe_notify_desktop(best, current) if is_entry else False
        beep_sent = self._maybe_trigger_beep(best, current, is_entry)
        return desktop_sent or beep_sent

    def _worker(self) -> None:
        for _ in range(MAX_NOTIFICATIONS):
            if self._stop.is_set():
                return
            try:
                title, message = self._queue.get(timeout=QUEUE_POLL_SECONDS)
            except queue.Empty:
                continue
            try:
                send_desktop_notification(title, message, sound=self._settings.sound)
            except Exception as exc:
                LOG.error('Unexpected notification error: %s', exc)

    def close(self) -> None:
        '''Stop the notification worker thread cleanly.'''
        self._stop.set()
        self._thread.join(timeout=JOIN_TIMEOUT_SECONDS)
