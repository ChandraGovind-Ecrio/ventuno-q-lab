"""Low-latency RTSP capture: a background thread keeps ONLY the latest frame.

OpenCV + FFmpeg backend, RTSP over TCP. The reader thread decodes as fast as
the stream delivers, so FFmpeg's internal buffer never fills up and consumers
always get the newest frame (no growing lag). Reconnects with backoff when the
stream drops or stalls.
"""
from __future__ import annotations

import collections
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

# Must be set before the first VideoCapture is opened.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .config import mask_url  # noqa: E402

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    image: np.ndarray       # BGR, HxWx3 (never mutated after publish)
    t_received: float       # time.monotonic() when decoded on this host
    seq: int                # increments per decoded frame (across reconnects)

    @property
    def age_s(self) -> float:
        return time.monotonic() - self.t_received


class LatestFrameCapture:
    def __init__(self, url: str, open_timeout_s: float = 10.0, read_timeout_s: float = 5.0,
                 reconnect_delay_s: float = 1.0, max_reconnect_delay_s: float = 15.0,
                 fps_window_s: float = 3.0):
        self._url = url
        self.safe_url = mask_url(url)
        self.open_timeout_s = open_timeout_s
        self.read_timeout_s = read_timeout_s
        self.reconnect_delay_s = reconnect_delay_s
        self.max_reconnect_delay_s = max_reconnect_delay_s
        self._fps_window_s = fps_window_s
        self._times: collections.deque[float] = collections.deque()
        self._latest: Optional[Frame] = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.reconnects = 0
        self.frames_total = 0
        self.reported_fps = 0.0       # what the stream header claims
        self.connected = False
        self.last_error = ""

    # -- lifecycle ----------------------------------------------------------
    def start(self) -> "LatestFrameCapture":
        self._thread = threading.Thread(target=self._run, name="rtsp-capture", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.read_timeout_s + 2)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # -- consumer API -------------------------------------------------------
    def latest(self) -> Optional[Frame]:
        return self._latest

    def wait_for_frame(self, timeout: float = 15.0, newer_than: int = -1) -> Frame:
        """Block until a frame with seq > newer_than exists; raise on timeout."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._latest is None or self._latest.seq <= newer_than:
                left = deadline - time.monotonic()
                if left <= 0 or self._stop.is_set():
                    raise TimeoutError(f"no frame from {self.safe_url} within {timeout:.0f}s "
                                       f"({self.last_error or 'no error reported'})")
                self._cond.wait(left)
            return self._latest

    @property
    def fps(self) -> float:
        """Measured decode rate over the last few seconds."""
        with self._cond:
            t = list(self._times)
        if len(t) < 2 or time.monotonic() - t[-1] > 2.0:
            return 0.0
        return (len(t) - 1) / (t[-1] - t[0])

    @property
    def frame_age_s(self) -> float:
        f = self._latest
        return f.age_s if f else float("inf")

    @property
    def resolution(self) -> tuple[int, int]:
        f = self._latest
        return (f.image.shape[1], f.image.shape[0]) if f else (0, 0)

    def stats(self) -> dict:
        w, h = self.resolution
        return {"url": self.safe_url, "connected": self.connected, "width": w, "height": h,
                "reported_fps": round(self.reported_fps, 2), "capture_fps": round(self.fps, 2),
                "frame_age_ms": round(self.frame_age_s * 1000, 1), "frames": self.frames_total,
                "reconnects": self.reconnects, "last_error": self.last_error}

    # -- reader thread ------------------------------------------------------
    def _open(self) -> Optional[cv2.VideoCapture]:
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(self.open_timeout_s * 1000),
                  cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(self.read_timeout_s * 1000)]
        cap = cv2.VideoCapture(self._url, cv2.CAP_FFMPEG, params)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.reported_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        return cap

    def _run(self) -> None:
        delay = self.reconnect_delay_s
        first = True
        while not self._stop.is_set():
            if not first:
                self.reconnects += 1
                log.warning("reconnecting to %s in %.1fs (%s)", self.safe_url, delay, self.last_error)
                if self._stop.wait(delay):
                    break
                delay = min(delay * 2, self.max_reconnect_delay_s)
            first = False
            cap = self._open()
            if cap is None:
                self.last_error = "open failed"
                continue
            log.info("connected to %s", self.safe_url)
            self.connected = True
            try:
                while not self._stop.is_set():
                    ok, img = cap.read()
                    if not ok or img is None:
                        self.last_error = "read failed / stream stalled"
                        break
                    now = time.monotonic()
                    delay = self.reconnect_delay_s  # healthy again -> reset backoff
                    with self._cond:
                        self.frames_total += 1
                        self._latest = Frame(img, now, self.frames_total)
                        self._times.append(now)
                        while self._times and now - self._times[0] > self._fps_window_s:
                            self._times.popleft()
                        self._cond.notify_all()
            finally:
                self.connected = False
                cap.release()
        with self._cond:
            self._cond.notify_all()
