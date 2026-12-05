'''Open source detectors: YOLOv8 (people/pets) and Haar cascade (faces).'''
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

Box = Tuple[int, int, int, int]
COCO_LABELS = {0: 'person', 15: 'cat', 16: 'dog'}
NO_TRACK_ID = -1


@dataclass(frozen=True)
class Detection:
    '''A tracked object in pixel coordinates (x1, y1, x2, y2).'''

    label: str
    box: Box
    confidence: float
    track_id: int


class ObjectTracker:
    '''Detects and tracks people, cats and dogs with YOLOv8 + ByteTrack.'''

    def __init__(self, model_path: str, confidence: float) -> None:
        if not model_path:
            raise ValueError('model_path must not be empty')
        if not 0.0 < confidence < 1.0:
            raise ValueError('confidence must be between 0 and 1')
        try:
            self._model = YOLO(model_path)
        except Exception as exc:
            raise RuntimeError(f'Failed to load YOLO model {model_path!r}') from exc
        self._confidence = confidence

    def track(self, frame: np.ndarray) -> List[Detection]:
        '''Run tracking on a single BGR frame.'''
        if frame is None or frame.size == 0:
            raise ValueError('frame must be a non-empty image')
        results = self._model.track(
            frame,
            persist=True,
            conf=self._confidence,
            classes=list(COCO_LABELS),
            tracker='bytetrack.yaml',
            verbose=False,
        )
        return _to_detections(results[0]) if results else []


def _to_detections(result) -> List[Detection]:
    '''Convert an Ultralytics result into Detection objects.'''
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    count = len(boxes)
    ids = boxes.id.int().tolist() if boxes.id is not None else [NO_TRACK_ID] * count
    rows = zip(boxes.xyxy.int().tolist(), boxes.cls.int().tolist(), boxes.conf.tolist(), ids)
    detections = []
    for xyxy, cls, conf, track_id in rows:
        label = COCO_LABELS.get(cls)
        if label is not None:
            detections.append(Detection(label, tuple(xyxy), float(conf), int(track_id)))
    return detections


class FaceDetector:
    '''Finds frontal faces inside person boxes using OpenCV Haar cascades.'''

    def __init__(self) -> None:
        path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self._cascade = cv2.CascadeClassifier(path)
        if self._cascade.empty():
            raise RuntimeError(f'Could not load face cascade from {path}')

    def detect(self, frame: np.ndarray, person_boxes: Sequence[Box]) -> List[Box]:
        '''Return face boxes in full-frame coordinates.'''
        if frame is None or frame.size == 0:
            raise ValueError('frame must be a non-empty image')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces: List[Box] = []
        for box in person_boxes:
            faces.extend(self._detect_in_region(gray, box))
        return faces

    def _detect_in_region(self, gray: np.ndarray, box: Box) -> List[Box]:
        x1, y1 = max(box[0], 0), max(box[1], 0)
        roi = gray[y1:box[3], x1:box[2]]
        if roi.size == 0:
            return []
        found = self._cascade.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
        return [(x1 + fx, y1 + fy, x1 + fx + fw, y1 + fy + fh) for (fx, fy, fw, fh) in found]
