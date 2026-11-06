"""Look-around search: pan the camera until the wanted object is seen.

How it works (measured on this camera, see README):
* Step-and-look: the camera pans for a short burst (~0.5 frame-widths, 3 s), STOPS, looks
  at the still picture for ~1 s, then pans again. Detection is far more reliable on a
  still picture than on a moving one (blur), so objects aren't swept past. Steps are
  shorter than the field of view, so every angle is seen from some stop.
* The camera reports no position and has hard pan end-stops, so the search detects an
  end-stop visually (a whole burst barely moved the scene) and reverses there.
* Plan: one leg to the first end (right first), then `rotations` full end-to-end passes
  (about 25 s each with the pauses). Total: 1 + `rotations` legs, so every angle is seen.
* A hit needs 2 consecutive detections >= SCAN_CONF while moving, then the
  camera stops, settles, and the object must still be detected while
  stationary (>= VERIFY_CONF). Otherwise it was blur/noise and scanning resumes.
* Safety: the search cancels itself on manual PTZ use, when no page is open,
  or when the video stream stalls; the PTZService dead-man also stops the
  camera if this thread dies. Commands are re-sent every 0.4 s.

The controller is pure logic over injected callables (ptz, detections, motion,
clock, sleep) so tests can run it against a simulated camera.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

SEARCH_PAN = 0.20          # measured: ~0.17 frame-widths/s (~17 s end to end)
SCAN_CONF = 0.35           # score needed while moving (blur lowers scores)
VERIFY_CONF = 0.30         # score needed once stopped
CONSEC_HITS = 2
RESEND_S = 0.4
TICK_S = 0.1
STEP_S = 3.0               # pan this long (~0.5 frame-widths at pan 0.20), then stop and look
STEP_MIN_TRAVEL = 0.08     # net scene movement (frame-widths) a burst must show, else: end-stop
LOOK_SETTLE_S = 0.8        # after stopping, use only frames taken this long after (picture settled)
LOOK_N = 3                 # fresh detections examined at each stop (pause of ~1.4 s in total)
NEAR_CONF = 0.25           # a sighting this strong but below VERIFY_CONF is a "near miss":
LOOK_EXTRA_N = 3           #   look at 3 more frames, accept if seen in NEAR_PERSIST of the 6
NEAR_PERSIST = 4
CONFIRM_STILL_DX = 0.003   # frame-widths per tick: below this the picture counts as still
CONFIRM_S = 0.5            # "found" is announced only after the picture was still this long
CONFIRM_MAX_S = 5.0
LEG_CAP_S = 30.0           # moving time (pauses excluded) after which a leg counts as finished
VERIFY_SETTLE_S = 1.1      # frames used for verification must be taken this long after stopping
COOLDOWN_S = 2.0           # after a false alarm, ignore hits this long so we move past the look-alike
ACTIVE = ("checking", "scanning", "verifying")


class SearchController:
    def __init__(self, ptz, get_det: Callable[[], dict], motion: Callable[[], Optional[tuple]],
                 viewer_alive: Callable[[], bool] = lambda: True,
                 frame_ok: Callable[[], bool] = lambda: True,
                 labels_for: Callable[[list], set] = lambda q: set(q),
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 speed: float = SEARCH_PAN):
        self.ptz, self._get_det, self._motion = ptz, get_det, motion
        self._viewer_alive, self._frame_ok, self._labels_for = viewer_alive, frame_ok, labels_for
        self._clock, self._sleep, self.speed = clock, sleep, speed
        self._startlock = threading.Lock()
        self._mlock = threading.Lock()       # serialises PTZ commands vs. cancel
        self._slock = threading.Lock()       # guards the status dict
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._queries: list[str] = []
        self._status = {"state": "idle", "message": "", "leg": 0, "legs": 0, "direction": "",
                        "queries": [], "found": None, "elapsed": 0.0, "false_alarms": 0,
                        "best_seen": None, "log": []}
        self._t0 = 0.0

    # -- public API ---------------------------------------------------------
    def start(self, queries: list[str], rotations: int = 2):
        with self._startlock:            # two near-simultaneous starts must never run two searches
            self.cancel("replaced by a new search")
            if self._thread is not None:
                self._thread.join(timeout=5)
            self._cancel.clear()
            self._queries = list(queries)
            self._set(state="checking", message="Looking in the current view…", leg=0,
                      legs=1 + rotations, direction="", queries=list(queries), found=None,
                      false_alarms=0, best_seen=None, log=[])
            self._thread = threading.Thread(target=self._main, args=(rotations,), name="search", daemon=True)
            self._thread.start()

    def cancel(self, reason: str = "cancelled") -> bool:
        """Stop searching and the camera. No-op (False) if no search is active."""
        with self._mlock:
            with self._slock:                      # flag + status change are one atomic step
                if self._status["state"] not in ACTIVE:
                    return False
                self._cancel.set()
                self._status.update(state="cancelled", message=reason)
            self.ptz.stop()
            return True

    def status(self) -> dict:
        with self._slock:
            s = dict(self._status)
        if s["state"] in ACTIVE:
            s["elapsed"] = round(self._clock() - self._t0, 1)
        return s

    def wait(self, timeout: float = 5.0):
        if self._thread is not None:
            self._thread.join(timeout)

    # -- internals ----------------------------------------------------------
    def _set(self, **kw):
        with self._slock:
            self._status.update(kw)

    def _tset(self, **kw):
        """Status update from the search thread: ignored after cancel() so it can't undo it."""
        with self._slock:
            if not self._cancel.is_set():
                self._status.update(kw)

    def _main(self, rotations: int):
        self._t0 = self._clock()
        try:
            self._run(rotations)
        except Exception as e:
            log.exception("search crashed")
            self._stop()
            self._tset(state="error", message=f"search failed: {type(e).__name__}: {e}")
        finally:
            self._tset(elapsed=round(self._clock() - self._t0, 1))

    def _send_move(self, pan: float) -> bool:
        with self._mlock:
            if self._cancel.is_set():
                return False
            self.ptz.move(pan, 0.0, 0.0)
            return True

    def _stop(self):
        """Stop the camera - unless cancelled: then cancel() already did, and any command
        sent now could replace the user's manual move."""
        with self._mlock:
            if not self._cancel.is_set():
                self.ptz.stop()

    def _fail(self, msg: str):
        self._stop()
        self._tset(state="error", message=msg)

    def _best(self, det: dict, thr: float) -> Optional[dict]:
        labels = self._labels_for(self._queries)
        hits = [d for d in det["detections"] if d["label"] in labels and d["score"] >= thr]
        return max(hits, key=lambda d: d["score"]) if hits else None

    def _observe(self, n: int, thr: float, after_t: float, timeout: float):
        """Wait for n fresh detections (for our queries, taken after after_t).
        -> (best hit or None, ok). ok=False means cancelled or detector stalled."""
        t_end = self._clock() + timeout
        got, best, last_seq = 0, None, None
        self._obs_scores, self._obs_near = [], None
        while got < n:
            if self._cancel.is_set():
                return None, False
            if self._clock() > t_end:
                self._fail("detector is not producing results")
                return None, False
            det = self._get_det()
            if (det["det_seq"] != last_seq and det["det_queries"] == self._queries
                    and det["det_t"] >= after_t):
                last_seq = det["det_seq"]
                got += 1
                h = self._best(det, thr)
                if h and (best is None or h["score"] > best["score"]):
                    best = h
                near = self._best(det, NEAR_CONF)
                self._obs_scores.append(near["score"] if near else 0.0)
                if near and (self._obs_near is None or near["score"] > self._obs_near["score"]):
                    self._obs_near = near
                self._note_seen(det, "stopped")
            self._sleep(0.05)
        return best, True

    def _ev(self, msg: str):
        """Append a line to the search log shown on the page (what it did and why)."""
        with self._slock:
            if not self._cancel.is_set():
                self._status["log"] = (self._status["log"] + [f"{self._clock() - self._t0:5.1f}s  {msg}"])[-40:]

    def _note_seen(self, det: dict, where: str):
        """Remember the strongest sighting of the wanted object so far (for the status bar)."""
        b = self._best(det, 0.0)
        if b:
            with self._slock:
                cur = self._status.get("best_seen")
                if cur is None or b["score"] > cur["score"]:
                    self._status["best_seen"] = {"label": b["label"], "score": round(b["score"], 2),
                                                 "where": where}

    def _look(self):
        """Examine the still picture at a stop. -> (hit | None, ok).
        A borderline sighting (>= NEAR_CONF but under VERIFY_CONF) gets a longer look: accepted if the
        object shows up in at least NEAR_PERSIST of 6 frames (a flickering look-alike won't)."""
        hit, ok = self._observe(LOOK_N, VERIFY_CONF, after_t=self._clock() + LOOK_SETTLE_S, timeout=10)
        if not ok:
            return hit, ok
        if hit:
            self._ev(f"stopped and looked: {hit['label']} {hit['score']:.2f} - found")
            return hit, ok
        scores, near = list(self._obs_scores), self._obs_near
        if not near:
            self._ev("stopped and looked: nothing")
            return None, True
        self._ev(f"stopped and looked: {near['label']} only {near['score']:.2f} (needs {VERIFY_CONF:.2f}) - looking longer")
        hit, ok = self._observe(LOOK_EXTRA_N, VERIFY_CONF, after_t=self._clock(), timeout=8)
        if not ok or hit:
            if hit:
                self._ev(f"longer look: {hit['label']} {hit['score']:.2f} - found")
            return hit, ok
        scores += self._obs_scores
        near = self._obs_near if (self._obs_near and (near is None or self._obs_near["score"] > near["score"])) else near
        n = sum(1 for x in scores if x >= NEAR_CONF)
        if n >= NEAR_PERSIST:
            self._ev(f"longer look: {near['label']} seen in {n}/{len(scores)} frames - accepted")
            return near, True
        self._ev(f"longer look: seen in only {n}/{len(scores)} frames - not accepted")
        return None, True

    def _confirm_stopped(self) -> bool:
        """Announce 'found' only when the picture really is still; re-send Stop if it is not
        (a Stop command can be lost on Wi-Fi). False if cancelled meanwhile."""
        t_end = self._clock() + CONFIRM_MAX_S
        still_since, last_stop, primed, moving_seen = None, -1e9, False, False
        while self._clock() < t_end:
            if self._cancel.is_set():
                return False
            now = self._clock()
            m = self._motion()
            if m is not None:
                if not primed:
                    primed = True                      # first reading spans the whole pause: ignore it
                elif abs(m[0]) < CONFIRM_STILL_DX:
                    still_since = now if still_since is None else still_since
                    moving_seen = False
                else:
                    still_since, moving_seen = None, True
            if still_since is not None and now - still_since >= CONFIRM_S:
                return True
            if moving_seen and now - last_stop >= 0.4:      # only when movement was actually observed
                self._ev("camera still moving after Stop - sending Stop again")
                self._stop()
                last_stop = now
            self._sleep(TICK_S)
        self._stop()
        return True

    def _found(self, hit: dict, how: str):
        self._tset(state="found", found=hit,
                  message=f"Found {hit['label']} ({hit['score']:.2f}) {how}")

    def _run(self, rotations: int):
        # 0) maybe it is already in view
        hit, ok = self._observe(2, VERIFY_CONF, after_t=self._clock(), timeout=45)
        if not ok:
            return
        if hit:
            return self._found(hit, "- already in view")
        legs, d = 1 + rotations, +1
        for leg in range(1, legs + 1):
            kind, hit = self._scan(d, leg, legs)
            if kind == "found":
                if not self._confirm_stopped():
                    return
                return self._found(hit, f"on sweep {leg}/{legs}")
            if kind in ("cancel", "abort"):
                return
            d = -d
        self._stop()
        bs = self.status().get("best_seen")
        self._tset(state="not_found", direction="",
                  message=f"Not found after {rotations} full sweep{'s' if rotations > 1 else ''}"
                          f" ({self.status()['false_alarms']} false alarm(s) ruled out)"
                          + (f". Closest sighting: {bs['label']} {bs['score']:.2f} (needs {VERIFY_CONF:.2f})"
                             if bs else ""))

    def _scan(self, d: int, leg: int, legs: int):
        side = "right" if d > 0 else "left"
        self._tset(state="scanning", leg=leg, direction=side,
                  message=f"Searching… sweep {leg}/{legs}, panning {side}")
        self._ev(f"sweep {leg}/{legs}: panning {side} in steps")
        t0 = self._clock()
        last_send, burst_start, burst_net, consec = -1e9, None, 0.0, 0
        ignore_until = 0.0
        last_seq = self._get_det()["det_seq"]
        while True:
            if self._cancel.is_set():
                return "cancel", None
            if not self._viewer_alive():
                self.cancel("stopped: the page was closed")
                return "cancel", None
            if not self._frame_ok():
                self._fail("stopped: camera video stalled")
                return "abort", None
            now = self._clock()
            if now - last_send >= RESEND_S:
                if not self._send_move(d * self.speed):
                    return "cancel", None
                last_send = now
                burst_start = burst_start if burst_start is not None else now
            self._sleep(TICK_S)
            now = self._clock()

            m = self._motion()
            if m is not None and burst_start is not None:
                burst_net += m[0]            # signed: video noise averages out, real motion adds up
            if now - t0 > LEG_CAP_S:
                self._stop()
                self._sleep(0.6)
                return "end", None

            if burst_start is not None and now - burst_start >= STEP_S:
                # end of a burst: stop, then look at the still picture
                self._stop()
                if abs(burst_net) < STEP_MIN_TRAVEL:     # a whole burst and the scene barely moved
                    self._ev(f"reached the {side} end-stop")
                    self._sleep(0.6)
                    return "end", None
                t_look = self._clock()
                hit, ok = self._look()
                if not ok:
                    return "abort", None
                if hit:
                    return "found", hit
                t0 += self._clock() - t_look            # pauses are not leg (moving) time
                last_send, burst_start, burst_net, consec = -1e9, None, 0.0, 0
                last_seq = self._get_det()["det_seq"]
                continue

            det = self._get_det()
            if det["det_seq"] != last_seq:
                last_seq = det["det_seq"]
                if det["det_queries"] == self._queries:
                    self._note_seen(det, "moving")
                hit = (det["det_queries"] == self._queries and now >= ignore_until
                       and self._best(det, SCAN_CONF))
                consec = consec + 1 if hit else 0
            if consec >= CONSEC_HITS:
                b = self._best(det, SCAN_CONF)
                self._ev(f"while moving: saw {b['label']} {b['score']:.2f} twice - stopping to check")
                self._stop()
                t_verify = self._clock()
                self._tset(state="verifying", message="Possible match - stopping to check…")
                hit, ok = self._observe(2, VERIFY_CONF, after_t=self._clock() + VERIFY_SETTLE_S,
                                        timeout=12)
                if not ok:
                    return "abort", None
                if hit:
                    self._ev(f"check: {hit['label']} {hit['score']:.2f} confirmed while stopped")
                    return "found", hit
                self._ev("check: not seen once stopped (blur or it left the view) - resuming")
                with self._slock:
                    self._status["false_alarms"] += 1
                self._tset(state="scanning",
                           message=f"Searching… sweep {leg}/{legs}, panning {side}")
                last_send, burst_start, burst_net, consec = -1e9, None, 0.0, 0
                t0 += self._clock() - t_verify          # time spent verifying is not leg time
                ignore_until = self._clock() + COOLDOWN_S
                last_seq = self._get_det()["det_seq"]


class MotionEstimator:
    """Horizontal scene motion between consecutive camera frames, as a fraction of
    frame width (phase correlation on 320x180 gray). Returns (dx, response) when a
    new frame has arrived, else None."""
    W, H = 320, 180

    def __init__(self, get_frame: Callable[[], object]):
        self._get_frame = get_frame
        self._win = cv2.createHanningWindow((self.W, self.H), cv2.CV_32F)
        self._prev: Optional[np.ndarray] = None
        self._seq = -1

    def __call__(self) -> Optional[tuple]:
        f = self._get_frame()
        if f is None or f.seq == self._seq:
            return None
        self._seq = f.seq
        g = cv2.resize(cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY), (self.W, self.H),
                       interpolation=cv2.INTER_AREA).astype(np.float32)
        prev, self._prev = self._prev, g
        if prev is None:
            return None
        (dx, _dy), resp = cv2.phaseCorrelate(prev, g, self._win)
        return dx / self.W, float(resp)
