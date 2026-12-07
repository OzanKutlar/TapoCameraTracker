'''Low-latency RTSP stream: a background thread keeps only the newest frame.'''
import logging
import os
import threading
import time
from typing import Optional

import cv2
import numpy as np

LOG = logging.getLogger(__name__)
MAX_BACKOFF_SECONDS = 30
MAX_GRABS = 10 ** 10
JOIN_TIMEOUT_SECONDS = 5.0
FFMPEG_OPTIONS_ENV = 'OPENCV_FFMPEG_CAPTURE_OPTIONS'


def configure_ffmpeg(transport: str) -> None:
    '''Ask the OpenCV FFmpeg backend for minimal buffering. Must run before opening.'''
    if transport not in ('tcp', 'udp'):
        raise ValueError('transport must be tcp or udp')
    os.environ[FFMPEG_OPTIONS_ENV] = (
        f'rtsp_transport;{transport}|fflags;nobuffer|flags;low_delay|max_delay;0'
        '|reorder_queue_size;0|probesize;32768|analyzeduration;0'
    )


def open_capture(url: str, attempts: int) -> cv2.VideoCapture:
    '''Open the RTSP stream, retrying a bounded number of times.'''
    for attempt in range(1, attempts + 1):
        capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            LOG.info('Connected to camera stream')
            return capture
        capture.release()
        LOG.warning('Connection attempt %d/%d failed', attempt, attempts)
        time.sleep(min(2 ** attempt, MAX_BACKOFF_SECONDS))
    raise ConnectionError(
        'Unable to open RTSP stream. Check TAPO_HOST, the camera account '
        'credentials, and that camera and PC are on the same network.'
    )


class CameraStream:
    '''Threaded RTSP reader. read() always returns the newest unseen frame.'''

    def __init__(self, rtsp_url: str, reconnect_attempts: int, transport: str = 'tcp') -> None:
        if not rtsp_url.startswith('rtsp://'):
            raise ValueError('rtsp_url must start with rtsp://')
        if reconnect_attempts < 1:
            raise ValueError('reconnect_attempts must be >= 1')
        self._url = rtsp_url
        self._attempts = reconnect_attempts
        self._transport = transport
        self._capture: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._last_seq = 0
        self._error: Optional[BaseException] = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def open(self) -> None:
        '''Connect and start the background grabber thread.'''
        configure_ffmpeg(self._transport)
        self._capture = open_capture(self._url, self._attempts)
        self._stop.clear()
        self._thread = threading.Thread(target=self._grab_loop, name='rtsp-grabber', daemon=True)
        self._thread.start()

    def _grab_loop(self) -> None:
        try:
            for _ in range(MAX_GRABS):
                if self._stop.is_set():
                    return
                self._grab_once()
        except Exception as exc:  # surfaced to the main thread by read()
            LOG.error('Frame grabber stopped: %s', exc)
            with self._cond:
                self._error = exc
                self._cond.notify_all()

    def _grab_once(self) -> None:
        ok, frame = self._capture.read()
        if ok and frame is not None:
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()
            return
        if self._stop.is_set():
            return
        LOG.warning('Frame read failed; reconnecting')
        self._capture.release()
        self._capture = open_capture(self._url, self._attempts)

    def read(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        '''Wait up to timeout seconds for a newer frame; None if none arrived.'''
        if self._thread is None:
            raise RuntimeError('Camera stream is not open')
        if timeout <= 0:
            raise ValueError('timeout must be positive')
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._last_seq or self._error is not None, timeout=timeout)
            if self._error is not None:
                raise ConnectionError('Camera stream lost') from self._error
            if self._seq == self._last_seq:
                return None
            self._last_seq = self._seq
            return self._frame

    def close(self) -> None:
        '''Stop the grabber thread and release the capture.'''
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=JOIN_TIMEOUT_SECONDS)
            self._thread = None
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> 'CameraStream':
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
