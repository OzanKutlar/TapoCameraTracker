'''Lightweight IoU-based tracker that assigns stable IDs to face boxes.'''
from typing import Dict, List, Optional, Sequence, Tuple

from .detectors import Box


def iou(a: Box, b: Box) -> float:
    '''Intersection-over-union of two (x1, y1, x2, y2) boxes.'''
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def best_match(box: Box, candidates: Sequence[Box], threshold: float) -> Optional[Box]:
    '''Return the candidate with highest IoU above threshold, if any.'''
    scored = [(iou(box, c), c) for c in candidates]
    scored = [s for s in scored if s[0] >= threshold]
    return max(scored, key=lambda s: s[0])[1] if scored else None


class FaceTracker:
    '''Keeps face IDs stable across frames; drops tracks after max_missed frames.'''

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 15) -> None:
        if not 0.0 < iou_threshold < 1.0:
            raise ValueError('iou_threshold must be between 0 and 1')
        if max_missed < 0:
            raise ValueError('max_missed must be >= 0')
        self._threshold = iou_threshold
        self._max_missed = max_missed
        self._tracks: Dict[int, Tuple[Box, int]] = {}
        self._next_id = 1

    def update(self, boxes: Sequence[Box]) -> Dict[int, Box]:
        '''Match new boxes to tracks; return currently visible {id: box}.'''
        unmatched: List[Box] = list(boxes)
        updated: Dict[int, Tuple[Box, int]] = {}
        for track_id, (box, missed) in self._tracks.items():
            match = best_match(box, unmatched, self._threshold)
            if match is None:
                if missed + 1 <= self._max_missed:
                    updated[track_id] = (box, missed + 1)
                continue
            unmatched.remove(match)
            updated[track_id] = (match, 0)
        for box in unmatched:
            updated[self._next_id] = (box, 0)
            self._next_id += 1
        self._tracks = updated
        return {tid: b for tid, (b, missed) in updated.items() if missed == 0}
