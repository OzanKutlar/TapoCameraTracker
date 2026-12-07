'''Pan/tilt auto-follow for Tapo cameras via pytapo, with an async command worker.'''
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


def _area(detection: Detection) -> int:
    x1, y1, x2, y2 = detection.box
    return max(0, x2 - x1) * max(0, y2 - y1)


def choose_target(detections: Sequence[Detection], locked_id: Optional[int]) -> Optional[Detection]:
    '''Keep the locked track if visible, else the largest person, cat, then dog.'''
    if locked_id is not None:
        for detection in detections:
            if detection.track_id == locked_id:
                return detection
    for label in TARGET_PRIORITY:
        candidates = [d for d in detections if d.label == label]
        if candidates:
            return max(candidates, key=_area)
    return None


def _clamp(value: int, limit: int) -> int:
    return max(-limit, min(limit, value))


def compute_move(box: Box, frame_shape: Tuple[int, ...], settings: PtzSettings) -> Optional[Tuple[int, int]]:
    '''Return a (pan, tilt) step proportional to the off-centre offset, or None.'''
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


def _offer_latest(commands: queue.Queue, item: Tuple[int, int]) -> None:
    '''Replace any pending command with the newest one.'''
    try:
        commands.get_nowait()
    except queue.Empty:
        pass
    try:
        commands.put_nowait(item)
    except queue.Full:
        LOG.debug('PTZ queue full; dropping move')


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
        self._last_move = 0.0
        self._locked_id: Optional[int] = None
        self._thread = threading.Thread(target=self._worker, name='ptz', daemon=True)
        self._thread.start()
        LOG.info('PTZ auto-follow enabled (%s)', settings.protocol)

    def update(self, detections: Sequence[Detection], frame_shape: Tuple[int, ...]) -> None:
        '''Pick a target and queue a move if it has drifted out of the dead zone.'''
        target = choose_target(detections, self._locked_id)
        self._locked_id = target.track_id if target is not None and target.track_id >= 0 else None
        if target is None or time.monotonic() - self._last_move < self._settings.cooldown:
            return
        move = compute_move(target.box, frame_shape, self._settings)
        if move is None:
            return
        self._last_move = time.monotonic()
        _offer_latest(self._commands, move)

    def _worker(self) -> None:
        for _ in range(MAX_COMMANDS):
            if self._stop.is_set():
                return
            try:
                pan, tilt = self._commands.get(timeout=QUEUE_POLL_SECONDS)
            except queue.Empty:
                continue
            self._send(pan, tilt)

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
