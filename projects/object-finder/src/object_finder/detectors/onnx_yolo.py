"""ONNX Runtime (CPU) detectors - the default backend on the VENTUNO Q.

PyTorch's aarch64 CPU wheel runs these models 3-6x slower than ORT on this
SoC (4x A78C + 4x A55) and scales badly with threads, so torch is used only
at setup time (ONNX export) and for CLIP text encoding of *new* queries.
"""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from .. import paths
from .base import Detections, Detector

log = logging.getLogger(__name__)
DEFAULT_THREADS = int(os.environ.get("OF_THREADS", "4"))   # = number of A78C cores
EMB_CACHE = paths.CACHE_DIR / "text_embeddings"


def letterbox(img: np.ndarray, size: int = 640, stride: int = 32):
    """Resize longest side to `size`, pad to a stride multiple (rect, like Ultralytics)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    pw, ph = (-nw) % stride, (-nh) % stride
    left, top = pw // 2, ph // 2
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT,
                             value=(114, 114, 114))
    x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return x, r, (left, top)


def postprocess(out: np.ndarray, cols: Sequence[int], r: float, pad: tuple[int, int],
                shape: tuple[int, int], conf: float, iou: float, max_det: int = 300):
    """out: (1, 4+nc, A) cxcywh + class scores -> (xyxy, class_index_in_cols, score)."""
    p = out[0]
    scores = p[4:][list(cols)]                      # (k, A)
    cls = scores.argmax(0)
    best = scores[cls, np.arange(scores.shape[1])]
    keep = best > conf
    if not keep.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, int), np.zeros(0, np.float32)
    cx, cy, w, h = p[:4, keep]
    cls, best = cls[keep], best[keep]
    xywh = np.stack([cx - w / 2, cy - h / 2, w, h], 1)
    idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), best.tolist(), cls.tolist(), conf, iou)
    idx = np.asarray(idx, int).reshape(-1)[:max_det]
    xywh, cls, best = xywh[idx], cls[idx], best[idx]
    boxes = np.empty_like(xywh)
    boxes[:, 0] = (xywh[:, 0] - pad[0]) / r
    boxes[:, 1] = (xywh[:, 1] - pad[1]) / r
    boxes[:, 2] = boxes[:, 0] + xywh[:, 2] / r
    boxes[:, 3] = boxes[:, 1] + xywh[:, 3] / r
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])
    return boxes.astype(np.float32), cls, best.astype(np.float32)


class _ORTBase(Detector):
    precision = "fp32"

    def __init__(self, onnx_path: Path, imgsz: int = 640, conf: float = 0.25, iou: float = 0.7,
                 threads: int = DEFAULT_THREADS):
        import onnxruntime as ort
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"{self.onnx_path} missing - run ./setup.sh")
        self.imgsz, self.conf, self.iou, self.threads = imgsz, conf, iou, threads
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.onnx_path), so, providers=["CPUExecutionProvider"])
        self.runtime = f"onnxruntime {ort.__version__}, {threads} threads"
        self.last_input_hw = (0, 0)

    @property
    def weight_files(self) -> list[Path]:
        return [self.onnx_path]

    def count_ops(self, frame, queries=None):
        """Operations executed for one detect() call (ORT profiler, real shapes). See common/ort_ops.py."""
        import onnxruntime as ort
        from common import ort_ops
        saved = self.session
        so = ort_ops.profiling_options(self.threads, paths.CACHE_DIR / "ort_profile", self.name)
        self.session = ort.InferenceSession(str(self.onnx_path), so, providers=["CPUExecutionProvider"])
        try:
            self.detect(frame, queries)
            return ort_ops.finish([self.session])
        finally:
            self.session = saved

    def _run(self, frame, feeds_extra: dict, cols, names) -> Detections:
        x, r, pad = letterbox(frame, self.imgsz)
        self.last_input_hw = x.shape[2:]
        out = self.session.run(None, {"images": x, **feeds_extra})[0]
        boxes, cls, scores = postprocess(out, cols, r, pad, frame.shape[:2], self.conf, self.iou)
        return Detections(boxes, [names[c] for c in cls], scores)


class YOLO11ORT(_ORTBase):
    name = "yolo11n"

    def __init__(self, onnx_path: Path = paths.MODELS_DIR / "yolo11n.onnx", **kw):
        super().__init__(onnx_path, **kw)
        from .coco import COCO_NAMES, coco_class_ids, canonical
        self.names = COCO_NAMES
        self._ids = coco_class_ids
        self.canonical = canonical
        self._warned: set[str] = set()

    def detect(self, frame, queries=None):
        if queries:
            ids, unmapped = self._ids(queries)
            for q in set(unmapped) - self._warned:
                self._warned.add(q)
                log.warning("'%s' is not a COCO class; YOLO11n cannot detect it", q)
            if not ids:
                return Detections.empty(unmapped=unmapped)
        else:
            ids = list(range(len(self.names)))
        return self._run(frame, {}, ids, [self.names[i] for i in ids])


class YOLOWorldORT(_ORTBase):
    """Open vocabulary: queries -> CLIP ViT-B/32 text embeddings (cached on disk
    per query string, CLIP loaded lazily only for unseen queries) -> ONNX input."""
    name = "yolo-world-s"
    CLIP_FILE = paths.MODELS_DIR / "clip" / "ViT-B-32.pt"

    def __init__(self, onnx_path: Optional[Path] = None, **kw):
        from ..export_onnx import WORLD_ONNX, WORLD_SLOTS
        super().__init__(onnx_path or WORLD_ONNX, **kw)
        self.slots = WORLD_SLOTS
        self._clip = None
        self._queries: tuple[str, ...] = ()
        self._txt = np.zeros((1, self.slots, 512), np.float32)
        self.clip_loaded = False

    @property
    def weight_files(self) -> list[Path]:
        return [self.onnx_path, self.CLIP_FILE]

    def _embed(self, queries: Sequence[str]) -> np.ndarray:
        EMB_CACHE.mkdir(parents=True, exist_ok=True)
        files = {q: EMB_CACHE / (hashlib.sha1(q.encode()).hexdigest()[:16] + ".npy") for q in queries}
        missing = [q for q, f in files.items() if not f.exists()]
        if missing:
            if self._clip is None:
                log.info("loading CLIP ViT-B/32 text encoder for new queries %s", missing)
                import torch
                from ultralytics.nn.text_model import build_text_model
                self._clip = build_text_model("clip:ViT-B/32", device=torch.device("cpu"))
                self.clip_loaded = True
            import torch
            with torch.inference_mode():
                emb = self._clip.encode_text(self._clip.tokenize(missing)).float().numpy()
            for q, e in zip(missing, emb):
                np.save(files[q], e.astype(np.float32))
        return np.stack([np.load(files[q]) for q in queries])

    def set_queries(self, queries: Sequence[str]) -> None:
        q = tuple(dict.fromkeys(s.strip().lower() for s in queries if s.strip()))
        if q == self._queries:
            return
        if not 0 < len(q) <= self.slots:
            raise ValueError(f"YOLO-World export supports 1..{self.slots} queries, got {len(q)}")
        txt = np.zeros((1, self.slots, 512), np.float32)
        txt[0, :len(q)] = self._embed(q)
        self._txt, self._queries = txt, q

    def detect(self, frame, queries=None):
        if queries:
            self.set_queries(queries)
        if not self._queries:
            raise ValueError("YOLO-World needs text queries")
        return self._run(frame, {"txt_feats": self._txt}, range(len(self._queries)), self._queries)
