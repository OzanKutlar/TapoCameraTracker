'''Drawing helpers for the pet tracker preview window.'''
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .detectors import Box, Detection

Color = Tuple[int, int, int]
COLORS: Dict[str, Color] = {
    'cat': (255, 140, 0),
    'dog': (0, 165, 255),
    'bird': (0, 220, 120),
}
OTHER_COLOR: Color = (200, 200, 200)
HUD_TEXT_COLOR: Color = (255, 255, 255)
TARGET_COLOR: Color = (0, 255, 255)
DEAD_ZONE_COLOR: Color = (140, 140, 140)
ALERT_BG_COLOR: Color = (0, 120, 255)


def draw_box(frame: np.ndarray, box: Box, text: str, color: Color, thickness: int) -> None:
    '''Draw a labelled rectangle on the frame in place.'''
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(frame, text, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)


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
    '''Draw a compact single- or multi-line status bar in the top-left corner.'''
    lines = [line for line in text.splitlines() if line]
    if not lines:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    line_gap = 6
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    max_width = max(width for width, _ in sizes)
    line_height = max(height for _, height in sizes)
    box_height = len(lines) * line_height + (len(lines) - 1) * line_gap + 14
    cv2.rectangle(frame, (6, 6), (max_width + 20, 6 + box_height), (0, 0, 0), -1)
    y = 13 + line_height
    for line in lines:
        cv2.putText(frame, line, (12, y), font, scale, HUD_TEXT_COLOR, thickness, cv2.LINE_AA)
        y += line_height + line_gap


def draw_alert_banner(frame: np.ndarray, text: str) -> None:
    '''Draw a highlighted alert badge in the bottom-left corner.'''
    height = frame.shape[0]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.55, 2)
    y2 = max(height - 8, th + 16)
    y1 = max(0, y2 - th - 14)
    cv2.rectangle(frame, (6, y1), (tw + 22, y2), ALERT_BG_COLOR, -1)
    cv2.putText(frame, text, (14, y2 - 6), font, 0.55, HUD_TEXT_COLOR, 2, cv2.LINE_AA)


def render(
    frame: np.ndarray,
    detections: List[Detection],
    locked_box: Optional[Box] = None,
    dead_zone: Optional[float] = None,
    hud_text: str = '',
    alert_text: str = '',
) -> np.ndarray:
    '''Annotate a frame with all detected objects, highlighted pet targets, and HUD.'''
    if dead_zone is not None and 0.0 < dead_zone < 1.0:
        draw_dead_zone(frame, dead_zone)
    for det in detections:
        if not det.is_target:
            draw_box(frame, det.box, f'{det.label} {det.confidence:.2f}', OTHER_COLOR, 1)
    for det in detections:
        if det.is_target:
            suffix = f' #{det.track_id}' if det.track_id >= 0 else ''
            draw_box(frame, det.box, f'{det.label}{suffix} {det.confidence:.2f}', COLORS.get(det.label, HUD_TEXT_COLOR), 2)
    if locked_box is not None:
        draw_target_crosshair(frame, locked_box)
    if hud_text:
        draw_hud(frame, hud_text)
    if alert_text:
        draw_alert_banner(frame, alert_text)
    return frame
