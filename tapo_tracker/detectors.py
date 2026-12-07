'''Open source detectors: YOLOv8 (people/pets) and Haar cascade (faces).'''
import logging
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

Box = Tuple[int, int, int, int]
COCO_LABELS = {0: 'person', 15: 'cat', 16: 'dog'}
NO_TRACK_ID = -1
VALID_DEVICES = ('auto', 'cpu', 'cuda')
LOG = logging.getLogger(__name__)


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
    '''A tracked object in pixel coordinates (x1, y1, x2, y2).'''

    label: str
    box: Box
    confidence: float
    track_id: int


class ObjectTracker:
    '''Detects and tracks people, cats and dogs with YOLOv8 + ByteTrack.'''

    def __init__(self, model_path: str, confidence: float, device: str = 'auto', inference_size: int = 640) -> None:
        if not model_path:
            raise ValueError('model_path must not be empty')
        if not 0.0 < confidence < 1.0:
            raise ValueError('confidence must be between 0 and 1')
        if inference_size < 32 or inference_size % 32 != 0:
            raise ValueError('inference_size must be a positive multiple of 32')
        try:
            self._model = YOLO(model_path)
        except Exception as exc:
            raise RuntimeError(f'Failed to load YOLO model {model_path!r}') from exc
        self._confidence = confidence
        self._device = select_device(device)
        self._imgsz = inference_size
        self._warmup(device)
        LOG.info('Using device %s', self._device)

    def _warmup(self, requested_device: str) -> None:
        '''Warm up the model and fall back to CPU in auto mode if CUDA fails.'''
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        try:
            self._model.predict(dummy, imgsz=64, device=self._device, half=self._device.startswith('cuda'), verbose=False)
        except (RuntimeError, NotImplementedError) as exc:
            if requested_device != 'auto' or self._device == 'cpu':
                raise RuntimeError(f'YOLO warmup failed on {self._device}: {exc}') from exc
            LOG.warning('CUDA warmup failed (%s); falling back to CPU', exc)
            self._device = 'cpu'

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
            device=self._device,
            imgsz=self._imgsz,
            half=self._device.startswith('cuda'),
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
        '''Return face boxes in full-frame coordinates (converts only person ROIs).'''
        if frame is None or frame.size == 0:
            raise ValueError('frame must be a non-empty image')
        if not person_boxes:
            return []
        faces: List[Box] = []
        for box in person_boxes:
            faces.extend(self._detect_in_region(frame, box))
        return faces

    def _detect_in_region(self, frame: np.ndarray, box: Box) -> List[Box]:
        height, width = frame.shape[:2]
        x1, y1 = max(box[0], 0), max(box[1], 0)
        x2, y2 = min(box[2], width), min(box[3], height)
        if x2 <= x1 or y2 <= y1:
            return []
        gray_roi = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        found = self._cascade.detectMultiScale(gray_roi, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
        return [(x1 + fx, y1 + fy, x1 + fx + fw, y1 + fy + fh) for (fx, fy, fw, fh) in found]
