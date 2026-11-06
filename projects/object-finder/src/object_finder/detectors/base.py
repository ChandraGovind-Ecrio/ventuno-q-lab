"""Detector interface shared by every backend (YOLO11n, YOLO-World, future ones)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


@dataclass
class Detections:
    boxes: np.ndarray                       # (N, 4) float32 xyxy, frame pixels
    labels: list[str]                       # N class names
    scores: np.ndarray                      # (N,) float32 in [0, 1]
    meta: dict = field(default_factory=dict)

    @classmethod
    def empty(cls, **meta) -> "Detections":
        return cls(np.zeros((0, 4), np.float32), [], np.zeros((0,), np.float32), meta)

    def __len__(self) -> int:
        return len(self.labels)

    def filter(self, min_score: float = 0.0, labels: Optional[set[str]] = None) -> "Detections":
        keep = [i for i in range(len(self)) if self.scores[i] >= min_score
                and (labels is None or self.labels[i] in labels)]
        return Detections(self.boxes[keep], [self.labels[i] for i in keep], self.scores[keep], self.meta)

    def to_list(self) -> list[dict]:
        return [{"label": l, "score": round(float(s), 4), "box": [round(float(v), 1) for v in b]}
                for b, l, s in zip(self.boxes, self.labels, self.scores)]


class Detector(ABC):
    """detect(frame, queries) -> Detections. `queries` are free-text object names.

    Closed-vocabulary detectors map queries onto their class list (and say
    which queries they could not map); open-vocabulary ones use them directly.
    """
    name: str = "detector"
    precision: str = "fp32"
    imgsz: int = 640

    @property
    @abstractmethod
    def weight_files(self) -> list[Path]:
        ...

    @abstractmethod
    def detect(self, frame: np.ndarray, queries: Optional[Sequence[str]] = None) -> Detections:
        ...

    def canonical(self, query: str) -> str:
        """Label this detector will output for a query (identity by default)."""
        return query.strip().lower()
