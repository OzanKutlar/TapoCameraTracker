'''Pan/tilt auto-follow for Tapo cameras via ONVIF or pytapo, with an async worker.'''
import logging
import queue
import threading
import time
from typing import Optional, Sequence, Tuple

from .config import PtzSettings
from .detectors import Box, Detection
from .onvif_ptz import OnvifPtzClient

LOG = logging.getLogger(__name__)
TARGET_PRIORITY = ('person', 'cat', 'dog')
MAX_COMMANDS = 10 ** 9
QUEUE_POLL_SECONDS = 0.5
JOIN_TIMEOUT_SECONDS = 5.0
MAX_PAN_STEP = 360
MAX_TILT_STEP = 45


def _box_area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _center_inside(inner: Box, outer: Box) -> bool:
    cx = (inner[0] + inner[2]) / 2
    cy = (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def choose_target(detections: Sequence[Detection], locked_id: Optional[int]) -> Optional[Detection]:
    '''Keep the locked track if visible, else the largest person, cat, then dog.'''
    if locked_id is not None:
        for detection in detections:
            if detection.track_id == locked_id:
                return detection
    for label in TARGET_PRIORITY:
        candidates = [d for d in detections if d.label == label]
        if candidates:
            return max(candidates, key=lambda d: _box_area(d.box))
    return None


def _aim_box(target: Detection, faces: Sequence[Box]) -> Box:
    '''Aim at a detected face inside a tracked person when visible; else the full box.'''
    if target.label != 'person' or not faces:
        return target.box
    inside = [f for f in faces if _center_inside(f, target.box)]
    return max(inside, key=_box_area) if inside else target.box


def _clamp(value: int, limit: int) -> int:
    return max(-limit, min(limit, value))


def compute_move(box: Box, frame_shape: Tuple[int, ...], settings: PtzSettings) -> Optional[Tuple[int, int]]:
    '''Return a clamped (pan, tilt) step proportional to the off-centre offset, or None.'''
    height, width = frame_shape[0], frame_shape[1]
    if width <= 0 or height <= 0:
        raise ValueError('frame_shape must have positive width and height')
    off_x = ((box[0] + box[2]) / 2 - width / 2) / (width / 2)
    off_y = ((box[1] + box[3]) / 2 - height / 2) / (height / 2)
    pan = round(off_x * settings.gain) if abs(off_x) >= settings.dead_zone else 0
    tilt = round(-off_y * settings.gain) if abs(off_y) >= settings.dead_zone else 0
    pan = _clamp(-pan if settings.invert_x else pan, MAX_PAN_STEP)
    tilt = _clamp(-tilt if settings.invert_y else tilt, MAX_TILT_STEP)
    return (pan, tilt) if pan or tilt else None


class _PytapoClient:
    '''Adapter giving pytapo the same move/close interface as OnvifPtzClient.'''

    def __init__(self, settings: PtzSettings) -> None:
        try:
            from pytapo import Tapo
        except ImportError as exc:
            raise RuntimeError('pytapo is not installed; run pip install -r requirements.txt') from exc
        try:
            if settings.cloud_password:
                self._tapo = Tapo(settings.host, settings.user, settings.password, cloudPassword=settings.cloud_password)
            else:
                self._tapo = Tapo(settings.host, settings.user, settings.password)
        except Exception as exc:
            raise RuntimeError(
                f'Tapo control API login failed as {settings.user!r}: {type(exc).__name__}: {exc}. '
                'Try PTZ_PROTOCOL=onvif or run py tools/ptz_login_check.py.'
            ) from exc

    def move(self, pan: int, tilt: int, stop_event: threading.Event) -> None:
        if not stop_event.is_set():
            self._tapo.moveMotor(pan, tilt)

    def close(self) -> None:
        try:
            self._tapo.close()
        except Exception as exc:
            LOG.debug('pytapo close failed: %s', exc)


def _connect(settings: PtzSettings):
    '''Create the configured PTZ motor client (ONVIF or pytapo).'''
    if settings.protocol == 'onvif':
        return OnvifPtzClient(settings.host, settings.user, settings.password, port=settings.onvif_port)
    return _PytapoClient(settings)


def _offer_latest(commands: queue.Queue, item: Tuple[int, int]) -> bool:
    '''Replace any pending command with the newest one. Returns True if queued.'''
    try:
        commands.get_nowait()
    except queue.Empty:
        pass
    try:
        commands.put_nowait(item)
        return True
    except queue.Full:
        LOG.debug('PTZ queue full; dropping move')
        return False


class PtzController:
    '''Decides moves on the main thread; sends them on a worker thread.'''

    def __init__(self, settings: PtzSettings) -> None:
        if not settings.enabled:
            raise ValueError('PtzController requires PTZ_ENABLED=true')
        if not settings.host:
            raise ValueError('PTZ host must not be empty')
        self._settings = settings
        self._client = _connect(settings)
        self._commands: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._busy = threading.Event()
        self._state_lock = threading.Lock()
        self._move_done_at = 0.0
        self._locked_id: Optional[int] = None
        self._thread = threading.Thread(target=self._worker, name='ptz', daemon=True)
        self._thread.start()
        LOG.info('PTZ auto-follow enabled (%s)', settings.protocol)

    @property
    def dead_zone(self) -> float:
        return self._settings.dead_zone

    @property
    def status_label(self) -> str:
        state = 'PAUSED' if self._paused.is_set() else 'ON'
        return f'PTZ: {self._settings.protocol} [{state}]'

    def toggle(self) -> None:
        '''Pause or resume camera movement without disconnecting.'''
        if self._paused.is_set():
            self._paused.clear()
            LOG.info('PTZ resumed')
        else:
            self._paused.set()
            LOG.info('PTZ paused')

    def update(self, detections: Sequence[Detection], faces: Sequence[Box], frame_shape: Tuple[int, ...]) -> Optional[Box]:
        '''Pick a target, queue a move if settled and outside the dead zone, and return the aim box.'''
        target = choose_target(detections, self._locked_id)
        self._locked_id = target.track_id if target is not None and target.track_id >= 0 else None
        if target is None:
            return None
        aim_box = _aim_box(target, faces)
        if not self._can_move():
            return aim_box
        move = compute_move(aim_box, frame_shape, self._settings)
        if move is not None:
            self._enqueue(move)
        return aim_box

    def _can_move(self) -> bool:
        if self._paused.is_set() or self._busy.is_set():
            return False
        with self._state_lock:
            elapsed = time.monotonic() - self._move_done_at
        return elapsed >= self._settings.cooldown

    def _enqueue(self, move: Tuple[int, int]) -> None:
        self._busy.set()
        if not _offer_latest(self._commands, move):
            self._busy.clear()

    def _worker(self) -> None:
        for _ in range(MAX_COMMANDS):
            if self._stop.is_set():
                return
            try:
                pan, tilt = self._commands.get(timeout=QUEUE_POLL_SECONDS)
            except queue.Empty:
                continue
            try:
                self._send(pan, tilt)
            finally:
                with self._state_lock:
                    self._move_done_at = time.monotonic()
                self._busy.clear()

    def _send(self, pan: int, tilt: int) -> None:
        try:
            self._client.move(pan, tilt, self._stop)
            LOG.debug('PTZ move pan=%d tilt=%d', pan, tilt)
        except Exception as exc:
            LOG.warning('PTZ move failed (%s): %s', type(exc).__name__, exc)

    def close(self) -> None:
        '''Stop the worker thread and close the PTZ client.'''
        self._stop.set()
        self._thread.join(timeout=JOIN_TIMEOUT_SECONDS)
        self._client.close()
