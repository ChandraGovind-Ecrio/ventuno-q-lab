"""Ultralytics (PyTorch CPU) reference detectors: YOLO11n and YOLO-World-s.

Kept for comparison only; on this SoC the ONNX Runtime backends (onnx_yolo.py)
are 3-6x faster. Registered as yolo11n-torch / yolo-world-torch."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .. import paths  # noqa: F401  (sets project-local cache env before torch import)
from .base import Detections, Detector

log = logging.getLogger(__name__)

from .coco import canonical as coco_canonical


def _to_detections(result, names: dict[int, str] | list[str], **meta) -> Detections:
    b = result.boxes
    if b is None or len(b) == 0:
        return Detections.empty(speed=result.speed, **meta)
    cls = b.cls.numpy().astype(int)
    return Detections(b.xyxy.numpy().astype(np.float32), [names[c] for c in cls],
                      b.conf.numpy().astype(np.float32), {"speed": result.speed, **meta})


class _UltralyticsBase(Detector):
    def __init__(self, weights: Path, imgsz: int = 640, conf: float = 0.25, iou: float = 0.7):
        import torch
        self.weights = Path(weights)
        if not self.weights.exists():
            raise FileNotFoundError(f"{self.weights} missing - run ./setup.sh")
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.runtime = f"pytorch {torch.__version__}, {torch.get_num_threads()} threads"

    @property
    def weight_files(self) -> list[Path]:
        return [self.weights]

    def _predict(self, frame, classes=None):
        return self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                  classes=classes, device="cpu", verbose=False)[0]


class YOLO11Detector(_UltralyticsBase):
    name = "yolo11n-torch"

    def __init__(self, weights: Path = paths.MODELS_DIR / "yolo11n.pt", **kw):
        super().__init__(weights, **kw)
        from ultralytics import YOLO
        self.model = YOLO(str(self.weights), task="detect")
        self.names: dict[int, str] = self.model.names
        self._ids = {v: k for k, v in self.names.items()}
        self._warned: set[str] = set()

    def canonical(self, query: str) -> str:
        return coco_canonical(query)

    def class_ids(self, queries: Optional[Sequence[str]]) -> Optional[list[int]]:
        if not queries:
            return None
        ids = []
        for q in queries:
            c = self.canonical(q)
            if c in self._ids:
                ids.append(self._ids[c])
            elif q not in self._warned:
                self._warned.add(q)
                log.warning("'%s' is not a COCO class; YOLO11n cannot detect it", q)
        return sorted(set(ids))

    def detect(self, frame, queries=None):
        ids = self.class_ids(queries)
        if ids == []:
            return Detections.empty(unmapped=list(queries))
        return _to_detections(self._predict(frame, classes=ids), self.names)


class YOLOWorldDetector(_UltralyticsBase):
    """YOLO-World v2 small. Text queries are encoded with CLIP ViT-B/32 once per
    distinct query set (cached), then inference runs without CLIP."""
    name = "yolo-world-s-torch"
    CLIP_FILE = paths.MODELS_DIR / "clip" / "ViT-B-32.pt"

    def __init__(self, weights: Path = paths.MODELS_DIR / "yolov8s-worldv2.pt", **kw):
        super().__init__(weights, **kw)
        if not self.CLIP_FILE.exists():
            raise FileNotFoundError(f"{self.CLIP_FILE} missing - run ./setup.sh")
        from ultralytics import YOLOWorld
        self.model = YOLOWorld(str(self.weights))
        self._queries: Optional[tuple[str, ...]] = None
        self.last_set_classes_s = 0.0

    @property
    def weight_files(self) -> list[Path]:
        return [self.weights, self.CLIP_FILE]

    def set_queries(self, queries: Sequence[str]) -> None:
        import time
        q = tuple(dict.fromkeys(s.strip().lower() for s in queries if s.strip()))
        if q != self._queries:
            t0 = time.perf_counter()
            self.model.set_classes(list(q))       # loads CLIP, encodes text, frees CLIP
            self.last_set_classes_s = time.perf_counter() - t0
            self._queries = q
            log.info("YOLO-World queries %s encoded in %.2fs", q, self.last_set_classes_s)

    def detect(self, frame, queries=None):
        if not queries and self._queries is None:
            raise ValueError("YOLO-World needs text queries")
        if queries:
            self.set_queries(queries)
        return _to_detections(self._predict(frame), list(self._queries))

