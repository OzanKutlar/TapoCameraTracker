'''Drawing helpers for the preview window.'''
from typing import Dict, List, Optional, Tuple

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
TARGET_COLOR: Color = (0, 255, 255)
DEAD_ZONE_COLOR: Color = (140, 140, 140)


def draw_box(frame: np.ndarray, box: Box, text: str, color: Color) -> None:
    '''Draw a labelled rectangle on the frame in place.'''
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, text, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def draw_dead_zone(frame: np.ndarray, dead_zone: float) -> None:
    '''Draw a subtle central box showing where PTZ ignores drift.'''
    height, width = frame.shape[:2]
    dx = int(width * dead_zone / 2)
    dy = int(height * dead_zone / 2)
    cx, cy = width // 2, height // 2
    cv2.rectangle(frame, (cx - dx, cy - dy), (cx + dx, cy + dy), DEAD_ZONE_COLOR, 1)


def draw_target_crosshair(frame: np.ndarray, box: Box) -> None:
    '''Mark the active PTZ aim point.'''
    cx = (box[0] + box[2]) // 2
    cy = (box[1] + box[3]) // 2
    cv2.drawMarker(frame, (cx, cy), TARGET_COLOR, cv2.MARKER_CROSS, 16, 2)


def draw_hud(frame: np.ndarray, text: str) -> None:
    '''Draw a compact status bar in the top-left corner.'''
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (6, 6), (tw + 18, th + 18), (0, 0, 0), -1)
    cv2.putText(frame, text, (12, th + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, DEFAULT_COLOR, 1, cv2.LINE_AA)


def render(
    frame: np.ndarray,
    detections: List[Detection],
    faces: Dict[int, Box],
    locked_box: Optional[Box] = None,
    dead_zone: Optional[float] = None,
    hud_text: str = '',
) -> np.ndarray:
    '''Annotate a frame with tracked objects, faces, PTZ target and HUD.'''
    if dead_zone is not None and 0.0 < dead_zone < 1.0:
        draw_dead_zone(frame, dead_zone)
    for det in detections:
        suffix = f' #{det.track_id}' if det.track_id >= 0 else ''
        text = f'{det.label}{suffix} {det.confidence:.2f}'
        draw_box(frame, det.box, text, COLORS.get(det.label, DEFAULT_COLOR))
    for face_id, box in faces.items():
        draw_box(frame, box, f'face #{face_id}', COLORS['face'])
    if locked_box is not None:
        draw_target_crosshair(frame, locked_box)
    if hud_text:
        draw_hud(frame, hud_text)
    return frame
