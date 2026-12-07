'''Open source YOLO + ByteTrack detector (displays all objects; marks pets as targets).'''
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Set, Tuple

import numpy as np
from ultralytics import YOLO

Box = Tuple[int, int, int, int]
COCO_LABELS = {14: 'bird', 15: 'cat', 16: 'dog'}
NO_TRACK_ID = -1
VALID_DEVICES = ('auto', 'cpu', 'cuda')
TRACKER_CONFIG = str(Path(__file__).resolve().parent / 'pet_bytetrack.yaml')
FALLBACK_TRACKER_CONFIG = 'bytetrack.yaml'
LOG = logging.getLogger(__name__)


def _resolve_tracker_config(config_path: str = TRACKER_CONFIG) -> str:
    '''Return the custom ByteTrack config if present, else fall back to Ultralytics default.'''
    path = Path(config_path)
    if path.is_file():
        return str(path)
    LOG.warning('Tracker config %s not found; falling back to %s', path, FALLBACK_TRACKER_CONFIG)
    return FALLBACK_TRACKER_CONFIG


def _install_cpu_nms_shim() -> bool:
    '''Run torchvision NMS on CPU for CUDA tensors when torchvision lacks a CUDA NMS kernel.'''
    import torch
    import torchvision
    import torchvision.ops.boxes as tv_boxes

    orig_nms = torchvision.ops.nms

    def _nms_with_cpu_fallback(boxes, scores, iou_threshold):
        if boxes.is_cuda:
            keep = orig_nms(boxes.detach().float().cpu(), scores.detach().float().cpu(), iou_threshold)
            return keep.to(boxes.device)
        return orig_nms(boxes, scores, iou_threshold)

    torchvision.ops.nms = _nms_with_cpu_fallback
    tv_boxes.nms = _nms_with_cpu_fallback
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device='cuda')
    scores = torch.tensor([1.0], device='cuda')
    return bool(torchvision.ops.nms(boxes, scores, 0.5).is_cuda)


def cuda_nms_available() -> bool:
    '''Return True if torch sees a GPU and NMS works on it (natively or via CPU-NMS shim).'''
    try:
        import torch
        import torchvision
    except ImportError as exc:
        LOG.warning('torch/torchvision import failed (%s); using CPU', exc)
        return False
    if not torch.cuda.is_available():
        return False
    try:
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device='cuda')
        scores = torch.tensor([1.0], device='cuda')
        torchvision.ops.nms(boxes, scores, 0.5)
        return True
    except (RuntimeError, NotImplementedError):
        pass
    try:
        if _install_cpu_nms_shim():
            LOG.info('torchvision lacks CUDA NMS; running YOLO on GPU with CPU-NMS shim')
            return True
    except Exception as exc:
        LOG.warning('CUDA CPU-NMS shim failed (%s); falling back to CPU', exc)
    return False


def select_device(requested: str) -> str:
    '''Resolve auto/cpu/cuda into a concrete Ultralytics device string.'''
    if requested not in VALID_DEVICES:
        raise ValueError(f'YOLO_DEVICE must be one of {VALID_DEVICES}, got {requested!r}')
    if requested == 'cpu':
        return 'cpu'
    cuda_ok = cuda_nms_available()
    if requested == 'cuda' and not cuda_ok:
        raise RuntimeError('YOLO_DEVICE=cuda but CUDA torch/torchvision is not usable')
    return 'cuda:0' if cuda_ok else 'cpu'


@dataclass(frozen=True)
class Detection:
    '''A detected/tracked object in pixel coordinates (x1, y1, x2, y2).'''

    label: str
    box: Box
    confidence: float
    track_id: int
    is_target: bool = True


class ObjectTracker:
    '''Detects all COCO objects in one pass and flags target pets for PTZ and logging.'''

    def __init__(
        self,
        model_path: str,
        confidence: float,
        device: str = 'auto',
        inference_size: int = 480,
        classes: Sequence[int] = (15, 16, 14),
    ) -> None:
        if not model_path:
            raise ValueError('model_path must not be empty')
        if not 0.0 < confidence < 1.0:
            raise ValueError('confidence must be between 0 and 1')
        if inference_size < 32 or inference_size % 32 != 0:
            raise ValueError('inference_size must be a positive multiple of 32')
        if not classes or any(cls not in COCO_LABELS for cls in classes):
            raise ValueError(f'classes must be a non-empty subset of {tuple(COCO_LABELS)}')
        try:
            self._model = YOLO(model_path)
        except Exception as exc:
            raise RuntimeError(f'Failed to load YOLO model {model_path!r}') from exc
        self._confidence = confidence
        self._device = select_device(device)
        self._imgsz = inference_size
        self._target_classes: Set[int] = set(classes)
        self._tracker = _resolve_tracker_config()
        self._warmup(device)
        LOG.info('Using device %s; PTZ pet targets: %s', self._device, ', '.join(COCO_LABELS[c] for c in classes))

    def _warmup(self, requested_device: str) -> None:
        '''Warm up the model and fall back to CPU in auto mode if CUDA fails.'''
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        try:
            self._model.predict(dummy, imgsz=64, device=self._device, verbose=False)
        except (RuntimeError, NotImplementedError) as exc:
            if requested_device != 'auto' or self._device == 'cpu':
                raise RuntimeError(f'YOLO warmup failed on {self._device}: {exc}') from exc
            LOG.warning('CUDA warmup failed (%s); falling back to CPU', exc)
            self._device = 'cpu'

    def track(self, frame: np.ndarray) -> List[Detection]:
        '''Detect and track all COCO objects on one BGR frame.'''
        if frame is None or frame.size == 0:
            raise ValueError('frame must be a non-empty image')
        results = self._model.track(
            frame,
            persist=True,
            conf=self._confidence,
            tracker=self._tracker,
            device=self._device,
            imgsz=self._imgsz,
            verbose=False,
        )
        return _to_detections(results[0], self._target_classes) if results else []


def _to_detections(result, target_classes: Set[int]) -> List[Detection]:
    '''Convert an Ultralytics result into Detection objects with pet target flags.'''
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    names = result.names or {}
    count = len(boxes)
    ids = boxes.id.int().tolist() if boxes.id is not None else [NO_TRACK_ID] * count
    rows = zip(boxes.xyxy.int().tolist(), boxes.cls.int().tolist(), boxes.conf.tolist(), ids)
    detections = []
    for xyxy, cls, conf, track_id in rows:
        label = COCO_LABELS.get(cls, str(names.get(cls, cls)))
        detections.append(Detection(label, tuple(xyxy), float(conf), int(track_id), cls in target_classes))
    return detections
