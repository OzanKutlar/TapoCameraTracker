'''Main processing loop.'''
import logging
from dataclasses import dataclass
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
WINDOW_NAME = 'Tapo Tracker (press q to quit)'
FRAME_TIMEOUT_SECONDS = 2.0


@dataclass
class Pipeline:
    '''Bundles the stateful components used per frame.'''

    objects: ObjectTracker
    faces: FaceDetector
    face_tracks: FaceTracker
    events: EventLog
    ptz: Optional[PtzController]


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
    '''Run detection, PTZ and tracking on one frame. Returns False when the user quits.'''
    detections = pipeline.objects.track(frame)
    if pipeline.ptz is not None:
        pipeline.ptz.update(detections, frame.shape)
    person_boxes = [d.box for d in detections if d.label == 'person']
    faces = pipeline.face_tracks.update(pipeline.faces.detect(frame, person_boxes))
    for det in detections:
        pipeline.events.record(det.label, det.track_id)
    for face_id in faces:
        pipeline.events.record('face', face_id)
    if not show_window:
        return True
    cv2.imshow(WINDOW_NAME, render(frame.copy(), detections, faces))
    return (cv2.waitKey(1) & 0xFF) != ord('q')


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
