'''Main processing loop.'''
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .camera import CameraStream
from .config import AppConfig
from .detectors import FaceDetector, ObjectTracker
from .events import EventLog
from .face_tracker import FaceTracker
from .ptz import PtzController
from .renderer import render

LOG = logging.getLogger(__name__)
WINDOW_NAME = 'Tapo Tracker (p=pause PTZ, q=quit)'
FRAME_TIMEOUT_SECONDS = 2.0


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
    faces: FaceDetector
    face_tracks: FaceTracker
    events: EventLog
    ptz: Optional[PtzController]
    fps: _FpsMeter = field(default_factory=_FpsMeter)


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


def build_pipeline(config: AppConfig) -> Pipeline:
    '''Create all detectors, trackers and the optional PTZ controller.'''
    return Pipeline(
        objects=ObjectTracker(config.model_path, config.confidence, config.device, config.inference_size),
        faces=FaceDetector(),
        face_tracks=FaceTracker(),
        events=EventLog(config.log_path),
        ptz=_start_ptz(config),
    )


def process_frame(frame: np.ndarray, pipeline: Pipeline, show_window: bool) -> bool:
    '''Run detection, face tracking, PTZ and rendering on one frame. Returns False on quit.'''
    detections = pipeline.objects.track(frame)
    person_boxes = [d.box for d in detections if d.label == 'person']
    faces = pipeline.face_tracks.update(pipeline.faces.detect(frame, person_boxes))
    locked_box = pipeline.ptz.update(detections, list(faces.values()), frame.shape) if pipeline.ptz is not None else None
    for det in detections:
        pipeline.events.record(det.label, det.track_id)
    for face_id in faces:
        pipeline.events.record('face', face_id)
    if not show_window:
        return True
    ptz_label = pipeline.ptz.status_label if pipeline.ptz is not None else 'PTZ: OFF'
    hud = f'{pipeline.fps.tick():.1f} FPS | {ptz_label} | p=pause q=quit'
    dead_zone = pipeline.ptz.dead_zone if pipeline.ptz is not None else None
    cv2.imshow(WINDOW_NAME, render(frame.copy(), detections, faces, locked_box, dead_zone, hud))
    key = cv2.waitKey(1) & 0xFF
    if key == ord('p') and pipeline.ptz is not None:
        pipeline.ptz.toggle()
    return key != ord('q')


def run(config: AppConfig) -> None:
    '''Connect to the camera and process frames until quit or MAX_FRAMES.'''
    pipeline = build_pipeline(config)
    try:
        with CameraStream(config.rtsp_url, config.reconnect_attempts, config.rtsp_transport) as camera:
            for _ in range(config.max_frames):
                frame = camera.read(timeout=FRAME_TIMEOUT_SECONDS)
                if frame is not None and not process_frame(frame, pipeline, config.show_window):
                    LOG.info('Quit requested')
                    break
    finally:
        if pipeline.ptz is not None:
            pipeline.ptz.close()
        if config.show_window:
            cv2.destroyAllWindows()
