'''Main processing loop with keyboard camera positioning, background mode, and cat alerts.'''
import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from .camera import CameraStream
from .config import AppConfig, load_pytapo_beep_credentials
from .detectors import ObjectTracker
from .events import EventLog
from .notifier import PetNotifier
from .ptz import CameraBeeper, PtzController
from .renderer import render

LOG = logging.getLogger(__name__)
WINDOW_NAME = 'Tapo Pet Tracker (WASD/Arrows=move, h=hide, q=quit)'
FRAME_TIMEOUT_SECONDS = 2.0
MANUAL_STEP_INCREMENT = 5

ARROW_KEY_DIRS = {
    2424832: (-1, 0),  # Windows Left
    2490368: (0, 1),   # Windows Up
    2555904: (1, 0),   # Windows Right
    2621440: (0, -1),  # Windows Down
    65361: (-1, 0),    # X11 Left
    65362: (0, 1),     # X11 Up
    65363: (1, 0),     # X11 Right
    65364: (0, -1),    # X11 Down
    63234: (-1, 0),    # macOS Left
    63232: (0, 1),     # macOS Up
    63235: (1, 0),     # macOS Right
    63233: (0, -1),    # macOS Down
}

WASD_DIRS = {
    'w': (0, 1),
    's': (0, -1),
    'a': (-1, 0),
    'd': (1, 0),
}


class _FpsMeter:
    '''Smoothed frame-rate counter.'''

    def __init__(self) -> None:
        self._last = time.monotonic()
        self._fps = 0.0

    def tick(self) -> float:
        now = time.monotonic()
        instant = 1.0 / max(now - self._last, 1e-6)
        self._last = now
        self._fps = instant if self._fps == 0.0 else 0.85 * self._fps + 0.15 * instant
        return self._fps


@dataclass
class Pipeline:
    '''Bundles the stateful components used per frame.'''

    objects: ObjectTracker
    events: EventLog
    ptz: Optional[PtzController]
    notifier: Optional[PetNotifier]
    beeper: Optional[CameraBeeper] = None
    window_open: bool = True
    fps: _FpsMeter = field(default_factory=_FpsMeter)
    show_all: bool = True


def _start_ptz(config: AppConfig) -> Optional[PtzController]:
    '''Start PTZ if enabled; on login failure keep tracking without camera movement.'''
    if not config.ptz.enabled:
        return None
    try:
        return PtzController(config.ptz)
    except RuntimeError as exc:
        LOG.error('%s', exc)
        LOG.warning('Continuing without camera movement')
        return None


def _start_camera_beeper(
    config: AppConfig,
    ptz: Optional[PtzController],
) -> Tuple[Optional[CameraBeeper], Optional[Callable[[], None]]]:
    '''Wire camera audio beep via active pytapo PTZ or standalone CameraBeeper fallback.'''
    if not config.notifications.camera_beep:
        return None, None
    duration = config.notifications.camera_beep_duration
    audio_id = config.notifications.camera_beep_audio_id
    volume = config.notifications.camera_beep_volume
    if ptz is not None and ptz.supports_beep:
        return None, lambda: ptz.trigger_beep(duration, audio_id=audio_id, volume=volume)
    user, password, cloud_password = load_pytapo_beep_credentials()
    if not password:
        LOG.warning('Camera beep requires PTZ_PROTOCOL=pytapo or PTZ_CLOUD_PASSWORD; continuing with desktop alerts only')
        return None, None
    try:
        beeper = CameraBeeper(config.ptz.host, user, password, cloud_password)
    except (ValueError, RuntimeError) as exc:
        LOG.error('%s', exc)
        LOG.warning('Continuing without camera beep')
        return None, None
    return beeper, lambda: beeper.trigger_beep(duration, audio_id=audio_id, volume=volume)


def _start_notifier(
    config: AppConfig,
    on_alert: Optional[Callable[[], None]],
) -> Optional[PetNotifier]:
    '''Start desktop/camera alert tracking if either alert channel is enabled.'''
    if not config.notifications.enabled and not config.notifications.camera_beep:
        return None
    return PetNotifier(config.notifications, on_alert=on_alert)


def build_pipeline(config: AppConfig) -> Pipeline:
    '''Create the detector, event log, optional PTZ controller, beeper, and notifier.'''
    ptz = _start_ptz(config)
    beeper, on_alert = _start_camera_beeper(config, ptz)
    return Pipeline(
        objects=ObjectTracker(
            config.model_path,
            config.confidence,
            config.device,
            config.inference_size,
            config.target_classes,
        ),
        events=EventLog(config.log_path),
        ptz=ptz,
        notifier=_start_notifier(config, on_alert),
        beeper=beeper,
        window_open=config.show_window,
    )


def _close_window(pipeline: Pipeline) -> None:
    '''Close the OpenCV preview window while keeping background monitoring active.'''
    if not pipeline.window_open:
        return
    pipeline.window_open = False
    try:
        cv2.destroyWindow(WINDOW_NAME)
        cv2.waitKey(1)
    except cv2.error:
        pass
    LOG.info(
        'Preview window closed; still monitoring in background. '
        'Press "v" in terminal to reopen view, "n" to mute alerts, "b" to toggle camera beep, or "q"/Ctrl+C to quit.'
    )


def _window_closed_by_user() -> bool:
    '''Return True if the user closed the OpenCV window via its titlebar button.'''
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def _resolve_move_dir(key: int, char: str) -> Optional[Tuple[int, int]]:
    if key in ARROW_KEY_DIRS:
        return ARROW_KEY_DIRS[key]
    return WASD_DIRS.get(char)


def _handle_window_key(key: int, pipeline: Pipeline) -> bool:
    '''Handle a keypress from the OpenCV window. Returns False on quit.'''
    if key == -1:
        return True
    char = chr(key).lower() if 0 <= key <= 0xFF else ''
    move_dir = _resolve_move_dir(key, char)
    if move_dir is not None:
        if pipeline.ptz is not None:
            pipeline.ptz.manual_move(move_dir[0], move_dir[1])
        else:
            LOG.warning('Camera movement unavailable (PTZ is disabled or failed to connect)')
        return True
    if char in ('[', '-') and pipeline.ptz is not None:
        pipeline.ptz.adjust_manual_step(-MANUAL_STEP_INCREMENT)
    elif char in (']', '+', '=') and pipeline.ptz is not None:
        pipeline.ptz.adjust_manual_step(MANUAL_STEP_INCREMENT)
    elif char == 'h':
        _close_window(pipeline)
    elif char == 'p' and pipeline.ptz is not None:
        pipeline.ptz.toggle()
    elif char == 'o':
        pipeline.show_all = not pipeline.show_all
        LOG.info('Showing %s boxes', 'all object' if pipeline.show_all else 'pet-only')
    elif char == 'n' and pipeline.notifier is not None:
        pipeline.notifier.toggle()
    elif char == 'b' and pipeline.notifier is not None:
        pipeline.notifier.toggle_camera_beep()
    elif char == 'q':
        return False
    return True


def _poll_terminal_key() -> Optional[str]:
    '''Read a single non-blocking key from an interactive Windows console, if available.'''
    if sys.platform != 'win32':
        return None
    try:
        import msvcrt
        if not msvcrt.kbhit():
            return None
        raw = msvcrt.getwch()
    except (ImportError, OSError):
        return None
    if raw in ('\x00', '\xe0'):
        try:
            if msvcrt.kbhit():
                msvcrt.getwch()
        except OSError:
            pass
        return None
    return raw.lower()


def _handle_background_input(pipeline: Pipeline) -> bool:
    '''Handle optional terminal shortcuts while running without a preview window.'''
    char = _poll_terminal_key()
    if char is None:
        return True
    if char == 'v':
        pipeline.window_open = True
        LOG.info('Preview window reopened')
    elif char == 'n' and pipeline.notifier is not None:
        pipeline.notifier.toggle()
    elif char == 'b' and pipeline.notifier is not None:
        pipeline.notifier.toggle_camera_beep()
    elif char in ('q', '\x03'):
        return False
    return True


def _build_hud(pipeline: Pipeline) -> str:
    ptz_label = pipeline.ptz.status_label if pipeline.ptz is not None else 'PTZ: OFF'
    alert_label = pipeline.notifier.status_label if pipeline.notifier is not None else 'Alerts: OFF'
    view_tag = 'ALL' if pipeline.show_all else 'PETS'
    line1 = f'{pipeline.fps.tick():.1f} FPS | {ptz_label} | {alert_label} | {view_tag}'
    line2 = 'WASD/Arrows:move [/]:step h:hide p:auto o:all n:alert b:beep q:quit'
    return f'{line1}\n{line2}'


def process_frame(frame: np.ndarray, pipeline: Pipeline) -> bool:
    '''Run detection, PTZ tracking, cat notifications, and optional rendering. Returns False on quit.'''
    detections = pipeline.objects.track(frame)
    pets = [d for d in detections if d.is_target]
    locked_box = pipeline.ptz.update(pets, frame.shape) if pipeline.ptz is not None else None
    for pet in pets:
        pipeline.events.record(pet.label, pet.track_id)
    if pipeline.notifier is not None:
        pipeline.notifier.update(detections)
    if not pipeline.window_open:
        return _handle_background_input(pipeline)
    dead_zone = (
        pipeline.ptz.dead_zone
        if pipeline.ptz is not None and pipeline.ptz.auto_follow_active
        else None
    )
    visible = detections if pipeline.show_all else pets
    alert_text = pipeline.notifier.alert_banner() if pipeline.notifier is not None else ''
    rendered = render(frame.copy(), visible, locked_box, dead_zone, _build_hud(pipeline), alert_text)
    cv2.imshow(WINDOW_NAME, rendered)
    key = cv2.waitKeyEx(1)
    if _window_closed_by_user():
        _close_window(pipeline)
        return True
    return _handle_window_key(key, pipeline)


def run(config: AppConfig) -> None:
    '''Connect to the camera and process frames until quit or MAX_FRAMES.'''
    pipeline = build_pipeline(config)
    try:
        with CameraStream(config.rtsp_url, config.reconnect_attempts, config.rtsp_transport) as camera:
            for _ in range(config.max_frames):
                frame = camera.read(timeout=FRAME_TIMEOUT_SECONDS)
                if frame is None:
                    if not pipeline.window_open and not _handle_background_input(pipeline):
                        LOG.info('Quit requested')
                        break
                    continue
                if not process_frame(frame, pipeline):
                    LOG.info('Quit requested')
                    break
    finally:
        if pipeline.notifier is not None:
            pipeline.notifier.close()
        if pipeline.beeper is not None:
            pipeline.beeper.close()
        if pipeline.ptz is not None:
            pipeline.ptz.close()
        if pipeline.window_open:
            cv2.destroyAllWindows()
