'''RTSP camera stream with bounded reconnection.'''
import logging
import time
from typing import Optional

import cv2
import numpy as np

LOG = logging.getLogger(__name__)
MAX_BACKOFF_SECONDS = 30


class CameraStream:
    '''Wraps cv2.VideoCapture for a Tapo RTSP stream.'''

    def __init__(self, rtsp_url: str, reconnect_attempts: int) -> None:
        if not rtsp_url.startswith('rtsp://'):
            raise ValueError('rtsp_url must start with rtsp://')
        if reconnect_attempts < 1:
            raise ValueError('reconnect_attempts must be >= 1')
        self._url = rtsp_url
        self._attempts = reconnect_attempts
        self._capture: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        '''Open the stream, retrying a bounded number of times.'''
        for attempt in range(1, self._attempts + 1):
            capture = cv2.VideoCapture(self._url, cv2.CAP_FFMPEG)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self._capture = capture
                LOG.info('Connected to camera stream')
                return
            capture.release()
            LOG.warning('Connection attempt %d/%d failed', attempt, self._attempts)
            time.sleep(min(2 ** attempt, MAX_BACKOFF_SECONDS))
        raise ConnectionError(
            'Unable to open RTSP stream. Check TAPO_HOST, the camera account '
            'credentials, and that camera and PC are on the same network.'
        )

    def read(self) -> Optional[np.ndarray]:
        '''Read one frame. Reconnects and returns None on failure.'''
        if self._capture is None:
            raise RuntimeError('Camera stream is not open')
        ok, frame = self._capture.read()
        if ok and frame is not None:
            return frame
        LOG.warning('Frame read failed; reconnecting')
        self.close()
        self.open()
        return None

    def close(self) -> None:
        '''Release the underlying capture.'''
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> 'CameraStream':
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
