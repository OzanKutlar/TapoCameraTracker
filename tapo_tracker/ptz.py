'''Pan/tilt auto-follow for Tapo cameras (continuous ONVIF velocity or step moves) with PD lead.'''
import logging
import queue
import threading
import time
from typing import Optional, Sequence, Tuple

from .config import PtzSettings
from .detectors import Box, Detection
from .onvif_ptz import OnvifPtzClient

LOG = logging.getLogger(__name__)
TARGET_PRIORITY = ('cat', 'dog', 'bird')
MAX_COMMANDS = 10 ** 9
QUEUE_POLL_SECONDS = 0.15
JOIN_TIMEOUT_SECONDS = 5.0
MIN_MOTOR_STEP = 5
MAX_MANUAL_STEP = 60
MAX_PAN_STEP = 360
MAX_TILT_STEP = 45
MAX_TARGET_SPEED = 2.0
MIN_CONT_VELOCITY = 0.5
VEL_CHANGE_THRESHOLD = 0.25
VEL_REFRESH_SECONDS = 0.55
WATCHDOG_SECONDS = 0.85
EDGE_COAST_SECONDS = 0.25

Command = Tuple[str, float, float]


def _box_area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _clamp_int(value: int, limit: int) -> int:
    return max(-limit, min(limit, value))


def _clamp_float(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _normalized_offset(box: Box, frame_shape: Tuple[int, ...]) -> Tuple[float, float]:
    height, width = frame_shape[0], frame_shape[1]
    if width <= 0 or height <= 0:
        raise ValueError('frame_shape must have positive width and height')
    off_x = ((box[0] + box[2]) / 2 - width / 2) / (width / 2)
    off_y = ((box[1] + box[3]) / 2 - height / 2) / (height / 2)
    return _clamp_float(off_x, 1.0), _clamp_float(off_y, 1.0)


def choose_target(detections: Sequence[Detection], locked_id: Optional[int]) -> Optional[Detection]:
    '''Keep the locked pet if visible, else the largest cat, dog, then bird.'''
    if locked_id is not None:
        for detection in detections:
            if detection.track_id == locked_id:
                return detection
    for label in TARGET_PRIORITY:
        candidates = [d for d in detections if d.label == label]
        if candidates:
            return max(candidates, key=lambda d: _box_area(d.box))
    return None


def _snap_step(raw: int, limit: int) -> int:
    if abs(raw) < MIN_MOTOR_STEP:
        return 0
    return _clamp_int(raw, limit)


def compute_step(off_x: float, off_y: float, settings: PtzSettings) -> Optional[Tuple[int, int]]:
    '''Compute a clamped (pan, tilt) step, ignoring tiny jitter steps.'''
    raw_pan = round(off_x * settings.gain) if abs(off_x) >= settings.dead_zone else 0
    raw_tilt = round(-off_y * settings.gain) if abs(off_y) >= settings.dead_zone else 0
    pan = _snap_step(-raw_pan if settings.invert_x else raw_pan, MAX_PAN_STEP)
    tilt = _snap_step(-raw_tilt if settings.invert_y else raw_tilt, MAX_TILT_STEP)
    return (pan, tilt) if pan or tilt else None


def compute_manual_step(
    pan_dir: int,
    tilt_dir: int,
    step_size: int,
    settings: PtzSettings,
) -> Optional[Tuple[int, int]]:
    '''Compute a clamped manual (pan, tilt) step from direction flags in {-1, 0, 1}.'''
    if pan_dir not in (-1, 0, 1) or tilt_dir not in (-1, 0, 1):
        raise ValueError('pan_dir and tilt_dir must be -1, 0, or 1')
    if pan_dir == 0 and tilt_dir == 0:
        return None
    clamped = max(MIN_MOTOR_STEP, min(MAX_MANUAL_STEP, step_size))
    raw_pan = pan_dir * clamped
    raw_tilt = tilt_dir * clamped
    pan = _clamp_int(-raw_pan if settings.invert_x else raw_pan, MAX_PAN_STEP)
    tilt = _clamp_int(-raw_tilt if settings.invert_y else raw_tilt, MAX_TILT_STEP)
    return (pan, tilt) if pan or tilt else None


def _axis_continuous_vel(offset: float, dead_zone: float, gain: float, invert: bool) -> float:
    if abs(offset) < dead_zone:
        return 0.0
    span = max(1.0 - dead_zone, 0.05)
    scaled = ((abs(offset) - dead_zone) / span) * (gain / 25.0)
    mag = min(max(scaled, MIN_CONT_VELOCITY), 1.0)
    vel = mag if offset > 0 else -mag
    return -vel if invert else vel


def compute_velocity(off_x: float, off_y: float, settings: PtzSettings) -> Tuple[float, float]:
    '''Compute continuous ONVIF (vx, vy) in [-1.0, 1.0].'''
    vx = _axis_continuous_vel(off_x, settings.dead_zone, settings.gain, settings.invert_x)
    vy = _axis_continuous_vel(-off_y, settings.dead_zone, settings.gain, settings.invert_y)
    return vx, vy


class _VelocityLead:
    '''Estimates smoothed target velocity to predict position ahead of stream latency.'''

    def __init__(self, lead_seconds: float) -> None:
        self._lead = lead_seconds
        self._track_id: Optional[int] = None
        self._last_pos: Optional[Tuple[float, float]] = None
        self._last_time = 0.0
        self._vel = (0.0, 0.0)

    def reset(self) -> None:
        self._track_id = None
        self._last_pos = None
        self._vel = (0.0, 0.0)

    def predict(self, track_id: Optional[int], off_x: float, off_y: float, now: float) -> Tuple[float, float]:
        if self._last_pos is not None and track_id is not None and track_id == self._track_id:
            dt = now - self._last_time
            if 0.01 <= dt <= 0.5:
                inst_vx = _clamp_float((off_x - self._last_pos[0]) / dt, MAX_TARGET_SPEED)
                inst_vy = _clamp_float((off_y - self._last_pos[1]) / dt, MAX_TARGET_SPEED)
                self._vel = (0.6 * self._vel[0] + 0.4 * inst_vx, 0.6 * self._vel[1] + 0.4 * inst_vy)
            else:
                self._vel = (0.0, 0.0)
        else:
            self._vel = (0.0, 0.0)
        self._track_id = track_id
        self._last_pos = (off_x, off_y)
        self._last_time = now
        pred_x = _clamp_float(off_x + self._vel[0] * self._lead, 1.0)
        pred_y = _clamp_float(off_y + self._vel[1] * self._lead, 1.0)
        return pred_x, pred_y


def _connect_pytapo(host: str, user: str, password: str, cloud_password: str):
    '''Connect to a Tapo camera via pytapo (port 443).'''
    if not host or not user or not password:
        raise ValueError('pytapo host, user, and password must not be empty')
    try:
        from pytapo import Tapo
    except ImportError as exc:
        raise RuntimeError('pytapo is not installed; run pip install -r requirements.txt') from exc
    try:
        if cloud_password:
            return Tapo(host, user, password, cloudPassword=cloud_password)
        return Tapo(host, user, password)
    except Exception as exc:
        raise RuntimeError(
            f'Tapo control API login failed as {user!r}: {type(exc).__name__}: {exc}. '
            'Try PTZ_PROTOCOL=onvif or run py tools/ptz_login_check.py.'
        ) from exc


class _PytapoClient:
    '''Adapter giving pytapo the same move/stop/beep/close interface as OnvifPtzClient.'''

    supports_continuous = False
    supports_beep = True

    def __init__(self, host: str, user: str, password: str, cloud_password: str = '') -> None:
        self._tapo = _connect_pytapo(host, user, password, cloud_password)

    def start_move(self, vx: float, vy: float) -> None:
        raise NotImplementedError('pytapo does not support continuous velocity mode')

    def stop(self) -> None:
        return None

    def move(self, pan: int, tilt: int, stop_event: threading.Event) -> None:
        if not stop_event.is_set():
            self._tapo.moveMotor(pan, tilt)

    def _get_speaker_volume(self) -> Optional[int]:
        if not hasattr(self._tapo, 'getAudioConfig'):
            return None
        try:
            cfg = self._tapo.getAudioConfig()
            raw = cfg.get('audio_config', {}).get('speaker', {}).get('volume')
            return int(raw) if raw is not None else None
        except Exception as exc:
            LOG.debug('Could not read camera speaker volume: %s', exc)
            return None

    def _set_speaker_volume(self, volume: int) -> None:
        if not hasattr(self._tapo, 'setSpeakerVolume'):
            return
        try:
            self._tapo.setSpeakerVolume(volume)
        except Exception as exc:
            LOG.warning('Could not set camera speaker volume to %d: %s', volume, exc)

    def _pulse_usr_def_audio(self, duration: float, stop_event: threading.Event, audio_id: int) -> bool:
        if not hasattr(self._tapo, 'testUsrDefAudio'):
            return False
        try:
            self._tapo.testUsrDefAudio(audio_id, True)
        except Exception as exc:
            msg = str(exc)
            if '-40106' in msg or '-40210' in msg:
                LOG.debug('testUsrDefAudio unsupported on this camera (%s); trying manual alarm', msg)
                return False
            raise
        try:
            stop_event.wait(duration)
        finally:
            try:
                self._tapo.testUsrDefAudio(audio_id, False)
            except Exception as exc:
                LOG.error('Failed to stop Tapo audio playback: %s', exc)
        return True

    def _pulse_manual_alarm(self, duration: float, stop_event: threading.Event) -> None:
        if not hasattr(self._tapo, 'startManualAlarm') or not hasattr(self._tapo, 'stopManualAlarm'):
            raise RuntimeError('Installed pytapo library does not support camera audio alerts')
        self._tapo.startManualAlarm()
        try:
            stop_event.wait(duration)
        finally:
            try:
                self._tapo.stopManualAlarm()
            except Exception as exc:
                LOG.error('Failed to stop Tapo camera alarm: %s', exc)

    def beep(
        self,
        duration: float,
        stop_event: threading.Event,
        audio_id: int = 1,
        volume: Optional[int] = None,
    ) -> None:
        '''Play a brief camera tone/alarm pulse, temporarily lowering speaker volume if requested.'''
        if not 0.1 <= duration <= 10.0:
            raise ValueError('beep duration must be between 0.1 and 10.0 seconds')
        if audio_id < 0:
            raise ValueError('audio_id must be >= 0')
        if volume is not None and not 1 <= volume <= 100:
            raise ValueError('volume must be between 1 and 100')
        if stop_event.is_set():
            return
        prev_volume: Optional[int] = None
        if volume is not None:
            prev_volume = self._get_speaker_volume()
            if prev_volume != volume:
                self._set_speaker_volume(volume)
        try:
            if not self._pulse_usr_def_audio(duration, stop_event, audio_id):
                self._pulse_manual_alarm(duration, stop_event)
        finally:
            if volume is not None and prev_volume is not None and prev_volume != volume:
                self._set_speaker_volume(prev_volume)

    def close(self) -> None:
        try:
            self._tapo.close()
        except Exception as exc:
            LOG.debug('pytapo close failed: %s', exc)


def test_camera_beep(
    host: str,
    user: str,
    password: str,
    cloud_password: str,
    duration: float,
    audio_id: int = 1,
    volume: Optional[int] = 30,
) -> None:
    '''Connect via pytapo, trigger one short audio pulse, and disconnect.'''
    client = _PytapoClient(host, user, password, cloud_password)
    try:
        client.beep(duration, threading.Event(), audio_id=audio_id, volume=volume)
    finally:
        client.close()


class CameraBeeper:
    '''Standalone background Tapo camera audio pulser when pytapo PTZ is not active.'''

    def __init__(self, host: str, user: str, password: str, cloud_password: str = '') -> None:
        self._client = _PytapoClient(host, user, password, cloud_password)
        self._stop = threading.Event()
        self._requested = threading.Event()
        self._lock = threading.Lock()
        self._beep_params: Tuple[float, int, Optional[int]] = (0.4, 1, 30)
        self._thread = threading.Thread(target=self._worker, name='camera-beep', daemon=True)
        self._thread.start()
        LOG.info('Standalone camera beeper ready (pytapo)')

    def trigger_beep(self, duration: float, audio_id: int = 1, volume: Optional[int] = None) -> bool:
        if not 0.1 <= duration <= 10.0:
            raise ValueError('beep duration must be between 0.1 and 10.0 seconds')
        if audio_id < 0:
            raise ValueError('audio_id must be >= 0')
        if volume is not None and not 1 <= volume <= 100:
            raise ValueError('volume must be between 1 and 100')
        if self._stop.is_set():
            return False
        with self._lock:
            self._beep_params = (duration, audio_id, volume)
        self._requested.set()
        return True

    def _worker(self) -> None:
        for _ in range(MAX_COMMANDS):
            if self._stop.is_set():
                return
            if not self._requested.wait(timeout=QUEUE_POLL_SECONDS):
                continue
            if self._stop.is_set():
                return
            self._requested.clear()
            with self._lock:
                duration, audio_id, volume = self._beep_params
            try:
                self._client.beep(duration, self._stop, audio_id=audio_id, volume=volume)
                LOG.info('Camera beep emitted (id=%d, %.1fs, vol=%s)', audio_id, duration, volume)
            except Exception as exc:
                LOG.warning('Camera beep failed (%s): %s', type(exc).__name__, exc)

    def close(self) -> None:
        self._stop.set()
        self._requested.set()
        self._thread.join(timeout=JOIN_TIMEOUT_SECONDS)
        self._client.close()


def _connect(settings: PtzSettings):
    '''Create the configured PTZ motor client (ONVIF or pytapo).'''
    if settings.protocol == 'onvif':
        return OnvifPtzClient(settings.host, settings.user, settings.password, port=settings.onvif_port)
    return _PytapoClient(settings.host, settings.user, settings.password, settings.cloud_password)


def _offer_latest(commands: queue.Queue, item: Command) -> bool:
    '''Replace any pending command with the newest one. Returns True if queued.'''
    try:
        commands.get_nowait()
    except queue.Empty:
        pass
    try:
        commands.put_nowait(item)
        return True
    except queue.Full:
        LOG.debug('PTZ queue full; dropping command')
        return False


def _vel_changed(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    sign_flip = (a[0] * b[0] < 0) or (a[1] * b[1] < 0)
    return sign_flip or abs(a[0] - b[0]) >= VEL_CHANGE_THRESHOLD or abs(a[1] - b[1]) >= VEL_CHANGE_THRESHOLD


class PtzController:
    '''Decides moves on the main thread; sends them on a worker thread.'''

    def __init__(self, settings: PtzSettings) -> None:
        if not settings.enabled:
            raise ValueError('PtzController requires PTZ_ENABLED=true')
        if not settings.host:
            raise ValueError('PTZ host must not be empty')
        self._settings = settings
        self._client = _connect(settings)
        self._continuous = settings.continuous and self._client.supports_continuous
        self._commands: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._paused = threading.Event()
        if not settings.auto_follow:
            self._paused.set()
        self._manual_step = max(MIN_MOTOR_STEP, min(MAX_MANUAL_STEP, settings.manual_step))
        self._busy = threading.Event()
        self._beep_requested = threading.Event()
        self._beep_params: Tuple[float, int, Optional[int]] = (0.4, 1, 30)
        self._state_lock = threading.Lock()
        self._move_done_at = 0.0
        self._locked_id: Optional[int] = None
        self._lead = _VelocityLead(settings.lead_seconds)
        self._last_seen_at = 0.0
        self._cmd_vel = (0.0, 0.0)
        self._cmd_sent_at = 0.0
        self._worker_moving = False
        self._worker_last_vel_at = 0.0
        self._thread = threading.Thread(target=self._worker, name='ptz', daemon=True)
        self._thread.start()
        mode = 'auto-follow' if settings.auto_follow else 'manual'
        LOG.info('PTZ ready (%s, %s, step=%d)', settings.protocol, mode, self._manual_step)

    @property
    def dead_zone(self) -> float:
        return self._settings.dead_zone

    @property
    def auto_follow_active(self) -> bool:
        return not self._paused.is_set()

    @property
    def supports_beep(self) -> bool:
        return bool(getattr(self._client, 'supports_beep', False))

    def trigger_beep(self, duration: float, audio_id: int = 1, volume: Optional[int] = None) -> bool:
        '''Queue a short audio beep pulse on the existing pytapo worker thread.'''
        if not 0.1 <= duration <= 10.0:
            raise ValueError('beep duration must be between 0.1 and 10.0 seconds')
        if audio_id < 0:
            raise ValueError('audio_id must be >= 0')
        if volume is not None and not 1 <= volume <= 100:
            raise ValueError('volume must be between 1 and 100')
        if not self.supports_beep or self._stop.is_set():
            return False
        with self._state_lock:
            self._beep_params = (duration, audio_id, volume)
        self._beep_requested.set()
        return True

    @property
    def status_label(self) -> str:
        if self._paused.is_set():
            return f'PTZ: MANUAL ({self._manual_step})'
        mode = 'cont' if self._continuous else 'step'
        return f'PTZ: AUTO {self._settings.protocol}/{mode}'

    def adjust_manual_step(self, delta: int) -> int:
        '''Adjust the manual keyboard movement step size.'''
        self._manual_step = max(MIN_MOTOR_STEP, min(MAX_MANUAL_STEP, self._manual_step + delta))
        LOG.info('PTZ manual step set to %d', self._manual_step)
        return self._manual_step

    def manual_move(self, pan_dir: int, tilt_dir: int) -> bool:
        '''Move the camera manually by one step (pan_dir/tilt_dir in {-1, 0, 1}).'''
        move = compute_manual_step(pan_dir, tilt_dir, self._manual_step, self._settings)
        if move is None:
            return False
        if not self._paused.is_set():
            self._paused.set()
            self._cmd_vel = (0.0, 0.0)
            LOG.info('Manual move requested; switched PTZ to manual mode')
        if self._busy.is_set():
            return False
        self._busy.set()
        if not _offer_latest(self._commands, ('step', float(move[0]), float(move[1]))):
            self._busy.clear()
            return False
        LOG.debug('Manual PTZ step pan=%d tilt=%d', move[0], move[1])
        return True

    def toggle(self) -> None:
        '''Toggle auto-follow on or off without disconnecting.'''
        if self._paused.is_set():
            self._paused.clear()
            LOG.info('PTZ auto-follow enabled')
        else:
            self._paused.set()
            self._request_stop()
            LOG.info('PTZ switched to manual mode')

    def update(self, detections: Sequence[Detection], frame_shape: Tuple[int, ...]) -> Optional[Box]:
        '''Track the target pet, queue movement, and return its bounding box.'''
        now = time.monotonic()
        target = choose_target(detections, self._locked_id)
        self._locked_id = target.track_id if target is not None and target.track_id >= 0 else None
        if target is None:
            self._lead.reset()
            if self._continuous and now - self._last_seen_at > EDGE_COAST_SECONDS:
                self._request_stop()
            return None
        self._last_seen_at = now
        if self._paused.is_set():
            return target.box
        off_x, off_y = _normalized_offset(target.box, frame_shape)
        pred_x, pred_y = self._lead.predict(self._locked_id, off_x, off_y, now)
        if self._continuous:
            self._update_continuous(pred_x, pred_y, now)
        else:
            self._update_step(pred_x, pred_y)
        return target.box

    def _update_continuous(self, pred_x: float, pred_y: float, now: float) -> None:
        vx, vy = compute_velocity(pred_x, pred_y, self._settings)
        if vx == 0.0 and vy == 0.0:
            self._request_stop()
            return
        moving = self._cmd_vel != (0.0, 0.0)
        stale = now - self._cmd_sent_at >= VEL_REFRESH_SECONDS
        if not moving or stale or _vel_changed((vx, vy), self._cmd_vel):
            self._cmd_vel = (vx, vy)
            self._cmd_sent_at = now
            _offer_latest(self._commands, ('vel', vx, vy))

    def _update_step(self, pred_x: float, pred_y: float) -> None:
        if self._busy.is_set():
            return
        with self._state_lock:
            elapsed = time.monotonic() - self._move_done_at
        if elapsed < self._settings.cooldown:
            return
        move = compute_step(pred_x, pred_y, self._settings)
        if move is None:
            return
        self._busy.set()
        if not _offer_latest(self._commands, ('step', float(move[0]), float(move[1]))):
            self._busy.clear()

    def _request_stop(self) -> None:
        if self._cmd_vel != (0.0, 0.0):
            self._cmd_vel = (0.0, 0.0)
            _offer_latest(self._commands, ('stop', 0.0, 0.0))

    def _worker(self) -> None:
        try:
            for _ in range(MAX_COMMANDS):
                if self._stop.is_set():
                    return
                self._worker_once()
        finally:
            if self._worker_moving:
                self._client.stop()
                self._worker_moving = False

    def _worker_once(self) -> None:
        if self._beep_requested.is_set():
            self._run_beep()
            return
        try:
            kind, a, b = self._commands.get(timeout=QUEUE_POLL_SECONDS)
        except queue.Empty:
            if self._beep_requested.is_set():
                self._run_beep()
                return
            if self._worker_moving and time.monotonic() - self._worker_last_vel_at >= WATCHDOG_SECONDS:
                self._client.stop()
                self._worker_moving = False
            return
        if kind == 'vel':
            self._run_vel(a, b)
        elif kind == 'stop':
            if self._worker_moving:
                self._client.stop()
                self._worker_moving = False
        elif kind == 'step':
            if self._worker_moving:
                self._client.stop()
                self._worker_moving = False
            self._run_step(int(a), int(b))

    def _run_beep(self) -> None:
        self._beep_requested.clear()
        if not self.supports_beep:
            return
        with self._state_lock:
            duration, audio_id, volume = self._beep_params
        if self._worker_moving:
            self._client.stop()
            self._worker_moving = False
        try:
            self._client.beep(duration, self._stop, audio_id=audio_id, volume=volume)
            LOG.info('Camera beep emitted (id=%d, %.1fs, vol=%s)', audio_id, duration, volume)
        except Exception as exc:
            LOG.warning('Camera beep failed (%s): %s', type(exc).__name__, exc)

    def _run_vel(self, vx: float, vy: float) -> None:
        try:
            self._client.start_move(vx, vy)
            self._worker_moving = True
            self._worker_last_vel_at = time.monotonic()
        except Exception as exc:
            LOG.warning('PTZ continuous move failed (%s): %s', type(exc).__name__, exc)

    def _run_step(self, pan: int, tilt: int) -> None:
        try:
            self._client.move(pan, tilt, self._stop)
            LOG.debug('PTZ step pan=%d tilt=%d', pan, tilt)
        except Exception as exc:
            LOG.warning('PTZ move failed (%s): %s', type(exc).__name__, exc)
        finally:
            with self._state_lock:
                self._move_done_at = time.monotonic()
            self._busy.clear()

    def close(self) -> None:
        '''Stop the worker thread, halt the motor, and close the PTZ client.'''
        self._stop.set()
        self._thread.join(timeout=JOIN_TIMEOUT_SECONDS)
        self._client.close()
