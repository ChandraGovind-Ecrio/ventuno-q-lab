"""Draw detections onto a copy of a frame (headless, OpenCV only)."""
import cv2
import numpy as np

from .detectors.base import Detections

_COLORS = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
           (10, 249, 72), (23, 204, 146), (134, 219, 61), (211, 188, 0), (209, 79, 99)]


def draw(frame: np.ndarray, dets: Detections, title: str = "") -> np.ndarray:
    out = frame.copy()
    scale = max(out.shape[1] / 1280, 0.6)
    th = max(int(2 * scale), 1)
    colors: dict[str, tuple] = {}
    for box, label, score in zip(dets.boxes.astype(int), dets.labels, dets.scores):
        c = colors.setdefault(label, _COLORS[len(colors) % len(_COLORS)])
        x1, y1, x2, y2 = box
        cv2.rectangle(out, (x1, y1), (x2, y2), c, th)
        text = f"{label} {score:.2f}"
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, th)
        cv2.rectangle(out, (x1, max(y1 - tht - 8, 0)), (x1 + tw + 6, max(y1, tht + 8)), c, -1)
        cv2.putText(out, text, (x1 + 3, max(y1 - 5, tht + 3)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * scale, (255, 255, 255), th, cv2.LINE_AA)
    if title:
        cv2.putText(out, title, (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                    (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.putText(out, title, (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                    (255, 255, 255), th, cv2.LINE_AA)
    return out
