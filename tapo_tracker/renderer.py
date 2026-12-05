'''Drawing helpers for the preview window.'''
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .detectors import Box, Detection

Color = Tuple[int, int, int]
COLORS: Dict[str, Color] = {
    'person': (0, 200, 0),
    'cat': (255, 140, 0),
    'dog': (0, 140, 255),
    'face': (0, 0, 255),
}
DEFAULT_COLOR: Color = (255, 255, 255)


def draw_box(frame: np.ndarray, box: Box, text: str, color: Color) -> None:
    '''Draw a labelled rectangle on the frame in place.'''
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, text, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def render(frame: np.ndarray, detections: List[Detection], faces: Dict[int, Box]) -> np.ndarray:
    '''Annotate a frame with tracked objects and faces.'''
    for det in detections:
        suffix = f' #{det.track_id}' if det.track_id >= 0 else ''
        text = f'{det.label}{suffix} {det.confidence:.2f}'
        draw_box(frame, det.box, text, COLORS.get(det.label, DEFAULT_COLOR))
    for face_id, box in faces.items():
        draw_box(frame, box, f'face #{face_id}', COLORS['face'])
    return frame
