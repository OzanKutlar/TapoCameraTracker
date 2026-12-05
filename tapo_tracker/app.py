'''Main processing loop.'''
import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .camera import CameraStream
from .config import AppConfig
from .detectors import FaceDetector, ObjectTracker
from .events import EventLog
from .face_tracker import FaceTracker
from .renderer import render

LOG = logging.getLogger(__name__)
WINDOW_NAME = 'Tapo Tracker (press q to quit)'


@dataclass
class Pipeline:
    '''Bundles the stateful components used per frame.'''

    objects: ObjectTracker
    faces: FaceDetector
    face_tracks: FaceTracker
    events: EventLog


def build_pipeline(config: AppConfig) -> Pipeline:
    '''Create all detectors and trackers.'''
    return Pipeline(
        objects=ObjectTracker(config.model_path, config.confidence, config.device),
        faces=FaceDetector(),
        face_tracks=FaceTracker(),
        events=EventLog(config.log_path),
    )


def process_frame(frame: np.ndarray, pipeline: Pipeline, show_window: bool) -> bool:
    '''Run detection and tracking on one frame. Returns False when the user quits.'''
    detections = pipeline.objects.track(frame)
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
        with CameraStream(config.rtsp_url, config.reconnect_attempts) as camera:
            for _ in range(config.max_frames):
                frame = camera.read()
                if frame is not None and not process_frame(frame, pipeline, config.show_window):
                    LOG.info('Quit requested')
                    break
    finally:
        if config.show_window:
            cv2.destroyAllWindows()
