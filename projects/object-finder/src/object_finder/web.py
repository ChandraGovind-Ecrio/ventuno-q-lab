"""Web app: live annotated stream + "find the <object>" queries.

Standard library only (ThreadingHTTPServer, MJPEG), so it adds no dependencies.

    GET  /                 UI (web_ui.html)
    GET  /stream.mjpg      annotated live video
    GET  /api/status       JSON: queries, detections, target offset, fps, latency
    POST /api/find         {"text": "find the mug", "search": true, "rotations": 2}
                           -> sets queries; with search=true the camera looks around for it
    POST /api/search/cancel  stop a running look-around search
    POST /api/stt?search=1&rotations=2   body = raw 16 kHz mono PCM16 (X-Sample-Rate header):
                           transcribes on the board; "find the ..." starts the same search
    GET  /audio.js         microphone recorder used by the page
    POST /api/detector     {"name": "yolo-world" | "yolo11n"}
    POST /api/ptz          {"action": "move", "pan": -1..1, "tilt": -1..1, "zoom": -1..1}
                           | {"action": "stop"} | {"action": "home"}

A single worker thread owns the capture + detector (ONNX sessions are not
shared across threads); HTTP handlers only set "pending" requests and read
results. Detection pauses when nobody is watching.

Later stages plug in here: `Target` already carries the normalised offset from
frame centre that a PTZController (ptz.py) will consume.
"""
from __future__ import annotations

import json
import logging
import socket
import ssl
import threading
import time
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlsplit

import cv2

from .commands import MAX_QUERIES, parse_find, parse_voice          # noqa: F401 (re-exported)
from .detectors.base import Detections
from .search import MotionEstimator, SearchController
from .stt import SttBusy, SttError, SttNotReady

log = logging.getLogger(__name__)
UI_FILE = Path(__file__).with_name("web_ui.html")
AUDIO_JS = Path(__file__).with_name("web_audio.js")
MAX_AUDIO_BYTES = 1_000_000         # ~31 s of 16 kHz PCM16; the speech service enforces 15 s
STREAM_WIDTH = 960
CENTER_TOL = 0.10          # |offset| below this (of half-frame) counts as centred
IDLE_AFTER_S = 15.0


# -- shared state ------------------------------------------------------------
@dataclass
class Target:
    label: str
    score: float
    box: list            # normalised xyxy 0..1
    dx: float            # -1 (left) .. 1 (right) of frame centre
    dy: float            # -1 (top)  .. 1 (bottom)
    centered: bool


class FrameHub:
    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg: Optional[bytes] = None
        self.id = 0

    def publish(self, jpeg: bytes):
        with self.cond:
            self.jpeg, self.id = jpeg, self.id + 1
            self.cond.notify_all()

    def wait(self, last_id: int, timeout: float = 5.0):
        with self.cond:
            self.cond.wait_for(lambda: self.id != last_id, timeout)
            return self.jpeg, self.id


def pick_target(dets: Detections, w: int, h: int) -> Optional[Target]:
    if not len(dets):
        return None
    i = int(dets.scores.argmax())
    x1, y1, x2, y2 = (float(v) for v in dets.boxes[i])
    dx = ((x1 + x2) / 2 - w / 2) / (w / 2)
    dy = ((y1 + y2) / 2 - h / 2) / (h / 2)
    return Target(dets.labels[i], round(float(dets.scores[i]), 3),
                  [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
                  round(dx, 3), round(dy, 3), abs(dx) < CENTER_TOL and abs(dy) < CENTER_TOL)


class FinderApp:
    def __init__(self, capture, detector_name: str = "yolo-world", conf: float = 0.25,
                 imgsz: int = 640, initial_queries=("mug", "chair", "laptop"), ptz=None, stt=None):
        self.cap = capture
        self.ptz = ptz                       # PTZService or None
        self.stt = stt                       # SttService or None
        self.conf, self.imgsz = conf, imgsz
        self.hub = FrameHub()
        self._lock = threading.Lock()
        self._detectors: dict = {}
        self._want_detector = detector_name
        self._want_queries = list(initial_queries)
        self.last_client = time.monotonic()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state = {"detector": detector_name, "queries": [], "unmapped": [], "busy": "starting",
                      "error": "", "detections": [], "target": None, "infer_ms": 0.0,
                      "infer_fps": 0.0, "idle": False, "frame": [0, 0],
                      "det_seq": 0, "det_queries": [], "det_t": 0.0}
        self.search = None
        if ptz is not None:
            self.search = SearchController(
                ptz, self.get_det, MotionEstimator(capture.latest),
                viewer_alive=lambda: time.monotonic() - self.last_client < IDLE_AFTER_S - 5,
                frame_ok=lambda: capture.connected and capture.frame_age_s < 3.0,
                labels_for=self.match_labels)

    # -- API used by HTTP handlers -------------------------------------------
    def find_text(self, text: str, search: bool = False, rotations: int = 2) -> dict:
        q = parse_find(text)
        if not q:
            raise ValueError("no object names found in that text")
        return self.apply_find(q, search, rotations)

    def apply_find(self, queries: list[str], search: bool = False, rotations: int = 2) -> dict:
        """Set what to look for; with search=True the camera also looks around for it."""
        if self.search:
            self.search.cancel("replaced by a new query")
        with self._lock:
            self._want_queries = list(queries)
        if not search:
            return {"queries": queries, "search": False}
        if self.search is None:
            return {"queries": queries, "search": False,
                    "warning": "PTZ is not available, so the camera can't look around"}
        self.start_search(queries, rotations)
        return {"queries": queries, "search": True}

    def set_detector(self, name: str):
        from .detectors import DETECTORS
        if name not in ("yolo-world", "yolo11n"):
            raise ValueError(f"detector must be yolo-world or yolo11n (got {name!r})")
        assert name in DETECTORS
        with self._lock:
            self._want_detector = name

    def status(self) -> dict:
        with self._lock:
            s = dict(self.state)
        s["capture"] = self.cap.stats()
        s["ptz"] = self.ptz.state() if self.ptz else None
        s["search"] = self.search.status() if self.search else None
        s["stt"] = self.stt.state() if self.stt else {"enabled": False}
        for k in ("det_seq", "det_queries", "det_t"):
            s.pop(k, None)
        s["pending_queries"] = list(self._want_queries)
        return s

    def touch(self):
        self.last_client = time.monotonic()

    # -- used by the look-around search ---------------------------------------
    def get_det(self) -> dict:
        with self._lock:
            return {k: self.state[k] for k in ("det_seq", "det_queries", "det_t", "detections")}

    def match_labels(self, queries) -> set:
        """Labels the current detector emits for these queries (e.g. mug -> cup for YOLO11n)."""
        det = self._detectors.get(self._want_detector)
        return {det.canonical(q) if det else q for q in queries}

    def start_search(self, queries: list[str], rotations: int):
        self.search.start(queries, max(1, min(2, int(rotations))))

    # -- worker --------------------------------------------------------------
    def start(self):
        self._thread = threading.Thread(target=self._run, name="detect-worker", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _get_detector(self, name):
        if name not in self._detectors:
            from .detectors import make_detector
            self._set(busy=f"loading {name}")
            self._detectors[name] = make_detector(name, conf=self.conf, imgsz=self.imgsz)
        return self._detectors[name]

    def _set(self, **kw):
        with self._lock:
            self.state.update(kw)

    def _run(self):
        seq, times = -1, []
        applied: tuple = ()
        while not self._stop.is_set():
            try:
                if time.monotonic() - self.last_client > IDLE_AFTER_S:
                    self._set(idle=True)
                    time.sleep(0.3)
                    continue
                with self._lock:
                    name, queries = self._want_detector, list(self._want_queries)
                det = self._get_detector(name)
                if (name, tuple(queries)) != applied:
                    if name == "yolo-world":
                        self._set(busy="encoding new words (first use can take ~10 s)")
                        det.set_queries(queries)       # may load CLIP once
                    applied = (name, tuple(queries))
                    self._set(detector=name, queries=queries, unmapped=[])
                try:
                    f = self.cap.wait_for_frame(5, newer_than=seq)
                except TimeoutError as e:
                    self._set(busy="", error=f"no frames: {e}")
                    continue
                seq = f.seq
                t0 = time.perf_counter()
                dets = det.detect(f.image, queries)
                ms = (time.perf_counter() - t0) * 1000
                times = (times + [time.monotonic()])[-20:]
                fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
                H, W = f.image.shape[:2]
                target = pick_target(dets, W, H)
                self.hub.publish(self._render(f.image, dets, target, ms))
                self._set(det_seq=self.state["det_seq"] + 1, det_queries=list(queries),
                          det_t=time.monotonic(),
                          busy="", error="", idle=False, detections=dets.to_list(),
                          unmapped=list(dets.meta.get("unmapped", [])),
                          target=asdict(target) if target else None,
                          infer_ms=round(ms, 1), infer_fps=round(fps, 1), frame=[W, H])
            except Exception as e:                       # keep the app alive, show the problem
                log.exception("worker error")
                self._set(busy="", error=f"{type(e).__name__}: {e}")
                time.sleep(1)

    def _render(self, img, dets: Detections, target: Optional[Target], ms: float) -> bytes:
        H, W = img.shape[:2]
        s = STREAM_WIDTH / W
        out = cv2.resize(img, (STREAM_WIDTH, round(H * s)), interpolation=cv2.INTER_AREA)
        oh, ow = out.shape[:2]
        cx, cy = ow // 2, oh // 2
        cv2.drawMarker(out, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 24, 1, cv2.LINE_AA)
        for box, label, score in zip(dets.boxes * s, dets.labels, dets.scores):
            x1, y1, x2, y2 = (int(v) for v in box)
            best = target is not None and label == target.label and abs(score - target.score) < 1e-3
            col = (0, 220, 0) if best else (0, 165, 255)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 if best else 2)
            txt = f"{label} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(out, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, max(y1, th + 8)), col, -1)
            cv2.putText(out, txt, (x1 + 3, max(y1 - 5, th + 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 0), 2, cv2.LINE_AA)
            if best:
                cv2.line(out, (cx, cy), ((x1 + x2) // 2, (y1 + y2) // 2), col, 1, cv2.LINE_AA)
        cv2.putText(out, f"{ms:.0f} ms", (8, oh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 72])
        return buf.tobytes()


# -- HTTP --------------------------------------------------------------------
def make_handler(app: FinderApp):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):      # quiet; never log request lines with data
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            app.touch()
            path = self.path.split("?")[0]
            if path == "/":
                body = UI_FILE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/audio.js":
                body = AUDIO_JS.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                self._json(app.status())
            elif path == "/stream.mjpg":
                self._stream()
            else:
                self._json({"error": "not found"}, 404)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            try:
                while True:
                    app.touch()
                    jpeg, last = app.hub.wait(last)
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _stt(self, n: int):
            if app.stt is None:
                return self._json({"error": "speech-to-text is disabled on this server"}, 503)
            if n <= 0 or n > MAX_AUDIO_BYTES:
                return self._json({"error": "audio body missing or too large"}, 413)
            pcm = self.rfile.read(n)
            qs = parse_qs(urlsplit(self.path).query)
            try:
                sr = int(self.headers.get("X-Sample-Rate", 16000))
                if not 8000 <= sr <= 48000:
                    raise ValueError("X-Sample-Rate must be 8000-48000")
                r = app.stt.transcribe_pcm(pcm, sr)
            except SttBusy as e:
                return self._json({"error": str(e)}, 429)
            except SttNotReady as e:
                return self._json({"error": str(e)}, 503)
            except (SttError, ValueError) as e:
                return self._json({"error": str(e)}, 400)
            queries = parse_voice(r["text"])
            out = dict(r, queries=queries, search=False)
            if queries:
                out.update(app.apply_find(queries, qs.get("search") == ["1"],
                                          int((qs.get("rotations") or ["2"])[0])))
            else:
                out["message"] = (f'Heard "{r["text"]}" - say "find the ..." (for example "find the chair")'
                                  if r["text"] else "Didn't catch any words - try again")
            self._json(out)

        def do_POST(self):
            app.touch()
            try:
                n = int(self.headers.get("Content-Length", 0))
                if self.path.split("?")[0] == "/api/stt":
                    return self._stt(n)
                if n > 4096:
                    return self._json({"error": "body too large"}, 413)
                data = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/find":
                    return self._json(app.find_text(str(data.get("text", "")), bool(data.get("search")),
                                                    int(data.get("rotations", 2))))
                if self.path == "/api/search/cancel":
                    return self._json({"cancelled": bool(app.search and app.search.cancel("stopped by user"))})
                if self.path == "/api/ptz":
                    if app.ptz is None:
                        return self._json({"error": "PTZ is disabled or not configured"}, 503)
                    act = data.get("action")
                    if app.search:
                        app.search.cancel("stopped: manual camera control")
                    if act == "move":
                        app.ptz.move(float(data.get("pan", 0)), float(data.get("tilt", 0)),
                                     float(data.get("zoom", 0)))
                    elif act == "stop":
                        app.ptz.stop()
                    elif act == "home":
                        app.ptz.home()
                    else:
                        return self._json({"error": "action must be move, stop or home"}, 400)
                    return self._json({"ok": True})
                if self.path == "/api/detector":
                    app.set_detector(str(data.get("name", "")))
                    return self._json({"ok": True})
                self._json({"error": "not found"}, 404)
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                self._json({"error": str(e)}, 400)

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    tls_ctx: Optional[ssl.SSLContext] = None

    def finish_request(self, request, client_address):
        """With TLS on, one port serves both: a TLS handshake (first byte 0x16) gets HTTPS, anything
        else (someone typing http://) gets a redirect to https:// instead of a dead connection."""
        if self.tls_ctx is None:
            return super().finish_request(request, client_address)
        request.settimeout(10)
        first = request.recv(1, socket.MSG_PEEK)
        if first == b"\x16":
            request = self.tls_ctx.wrap_socket(request, server_side=True)    # handshake in this thread
            return self.RequestHandlerClass(request, client_address, self)
        if first:
            head = request.recv(4096).decode("latin-1", "replace")
            host = next((l.split(":", 1)[1].strip() for l in head.split("\r\n")
                         if l.lower().startswith("host:")), None) or f"{client_address[0]}:{self.server_address[1]}"
            path = head.split(" ", 2)[1] if head.count(" ") >= 2 else "/"
            body = f"This page is served over HTTPS: https://{host}{path}\n".encode()
            request.sendall(b"HTTP/1.1 301 Moved Permanently\r\nLocation: https://" + host.encode() + path.encode()
                            + b"\r\nContent-Type: text/plain\r\nContent-Length: " + str(len(body)).encode()
                            + b"\r\nConnection: close\r\n\r\n" + body)

    def handle_error(self, request, client_address):      # clients that hang up / speak plain HTTP to a TLS port
        import sys
        if isinstance(sys.exc_info()[1], (ssl.SSLError, ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def serve(app: FinderApp, host: str, port: int, tls: Optional[tuple] = None):
    """tls = (cert_path, key_path) serves HTTPS (needed for the browser microphone)."""
    srv = _Server((host, port), make_handler(app))
    if tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(str(tls[0]), str(tls[1]))
        srv.tls_ctx = ctx        # applied per connection in _Server.finish_request (also redirects plain http)
    try:
        srv.serve_forever()
    finally:
        if app.search:
            app.search.cancel("server stopping")
        srv.server_close()
