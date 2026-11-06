"""Detector registry. Backends are imported lazily (keeps `import` cheap)."""
from .base import Detections, Detector

__all__ = ["Detections", "Detector", "make_detector", "DETECTORS"]

DETECTORS = {
    # name: (module, class)
    "yolo11n": ("onnx_yolo", "YOLO11ORT"),              # default: ONNX Runtime CPU
    "yolo-world": ("onnx_yolo", "YOLOWorldORT"),
    "yolo11n-torch": ("ultralytics_yolo", "YOLO11Detector"),      # PyTorch reference
    "yolo-world-torch": ("ultralytics_yolo", "YOLOWorldDetector"),
}


def make_detector(name: str, **kw) -> Detector:
    import importlib
    if name not in DETECTORS:
        raise SystemExit(f"unknown detector {name!r}; choose from {sorted(DETECTORS)}")
    mod, cls = DETECTORS[name]
    return getattr(importlib.import_module(f".{mod}", __package__), cls)(**kw)
