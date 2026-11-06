"""PTZ control over ONVIF.

* PTZController: the small protocol the rest of the app depends on, so a
  simulator (tests) or another camera type can be swapped in.
* OnvifPTZ: ContinuousMove / Stop / GotoHomePosition via onvif-zeep. Presets
  are deliberately NOT used (they could overwrite presets saved on the camera).
* PTZService: runs commands on its own thread (SOAP calls take 50-300 ms, so
  HTTP handlers never block), de-duplicates repeated "keep moving" commands,
  and acts as a dead-man switch: if no move command arrives for `hold_s`, it
  sends Stop. Each ContinuousMove also carries a camera-side timeout.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Callable, Optional, Protocol

log = logging.getLogger(__name__)


class PTZController(Protocol):
    def move(self, pan: float, tilt: float, zoom: float = 0.0) -> None:
        """Continuous move; velocities in [-1, 1] (+pan = right, +tilt = up, +zoom = in)."""

    def stop(self) -> None:
        ...

    def home(self) -> None:
        ...


class OnvifPTZ:
    def __init__(self, host: str, port: int, user: str, password: str,
                 profile_token: Optional[str] = None, move_timeout_s: int = 2):
        from onvif import ONVIFCamera
        from .onvif_lookup import _wsdl_dir
        cam = ONVIFCamera(host, port, user, password, _wsdl_dir())
        self._ptz = cam.create_ptz_service()
        self._token = profile_token or cam.create_media_service().GetProfiles()[0].token
        self._timeout = f"PT{int(move_timeout_s)}S"

    def move(self, pan, tilt, zoom=0.0):
        req = self._ptz.create_type("ContinuousMove")
        req.ProfileToken = self._token
        req.Velocity = {"PanTilt": {"x": pan, "y": tilt}, "Zoom": {"x": zoom}}
        req.Timeout = self._timeout
        self._ptz.ContinuousMove(req)

    def stop(self):
        self._ptz.Stop({"ProfileToken": self._token, "PanTilt": True, "Zoom": True})

    def home(self):
        self._ptz.GotoHomePosition({"ProfileToken": self._token})


def _clamp(v: float) -> float:
    v = float(v)
    if not math.isfinite(v):
        raise ValueError("velocity must be a finite number")
    return max(-1.0, min(1.0, v))


class PTZService:
    """Thread-safe front end. `factory` builds the controller lazily (in the worker
    thread) so a slow/unreachable camera never blocks startup; it retries every 5 s."""

    def __init__(self, factory: Callable[[], PTZController], hold_s: float = 1.2,
                 resend_s: float = 0.8, stop_on_connect: bool = False):
        self._factory = factory
        self._stop_on_connect = stop_on_connect      # a previous run may have died mid-move
        self.hold_s, self.resend_s = hold_s, resend_s
        self._cond = threading.Condition()
        self._pending: Optional[tuple] = None
        self._stop_evt = threading.Event()
        self._ctl: Optional[PTZController] = None
        self._sent: Optional[tuple] = None
        self._sent_t = 0.0
        self._last_cmd_t = 0.0
        self._next_connect = 0.0
        self._repeat_stops: list[float] = []     # times at which to send Stop again (lost-packet insurance)
        self.moving = False
        self.error = ""
        self.connected = False
        self.last_action = ""
        self._thread = threading.Thread(target=self._run, name="ptz", daemon=True)
        self._thread.start()

    # -- API (non-blocking) -------------------------------------------------
    def move(self, pan: float, tilt: float, zoom: float = 0.0):
        v = (_clamp(pan), _clamp(tilt), _clamp(zoom))
        self._post(("stop",) if v == (0.0, 0.0, 0.0) else ("move", *v))

    def stop(self):
        self._post(("stop",))

    def home(self):
        self._post(("home",))

    def state(self) -> dict:
        return {"connected": self.connected, "moving": self.moving, "error": self.error,
                "last": self.last_action}

    def close(self):
        """Stop the camera (synchronously) and end the worker."""
        self._stop_evt.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=3)
        if self._ctl is not None and self.moving:
            try:
                self._ctl.stop()
            except Exception:
                pass

    def _post(self, cmd: tuple):
        with self._cond:
            if cmd[0] == "move":
                self._last_cmd_t = time.monotonic()
            self._pending = cmd
            self._cond.notify()

    # -- worker -------------------------------------------------------------
    def _connect(self) -> bool:
        if self._ctl is not None:
            return True
        if time.monotonic() < self._next_connect:
            return False
        try:
            self._ctl = self._factory()
            self.connected, self.error = True, ""
            log.info("PTZ connected")
            if self._stop_on_connect:
                self._stop_on_connect = False
                try:
                    self._ctl.stop()                 # harmless when idle; halts a camera left moving
                except Exception as e:
                    log.warning("initial Stop failed: %s", e)
            return True
        except Exception as e:
            self.connected = False
            self.error = f"PTZ unavailable: {type(e).__name__}: {str(e)[:120]}"
            self._next_connect = time.monotonic() + 5
            log.warning(self.error)
            return False

    def _send(self, fn, desc):
        try:
            fn()
            self.error = ""
            self.last_action = desc
        except Exception as e:
            self.error = f"PTZ command failed: {type(e).__name__}: {str(e)[:120]}"
            log.warning(self.error)
            self._ctl = None            # reconnect on next command
            self.connected = False
            self.moving = False

    def _run(self):
        self._connect()                     # connect eagerly once; later attempts happen on demand
        while not self._stop_evt.is_set():
            with self._cond:
                if self._pending is None:
                    self._cond.wait(0.2)
                cmd, self._pending = self._pending, None
            now = time.monotonic()
            if cmd is not None:
                if not self._connect():
                    continue
                if cmd[0] == "move":
                    _, pan, tilt, zoom = cmd
                    # Same velocity as the one already running: only refresh occasionally.
                    if self._sent == cmd[1:] and self.moving and now - self._sent_t < self.resend_s:
                        continue
                    self._send(lambda: self._ctl.move(pan, tilt, zoom),
                               f"move pan={pan:+.2f} tilt={tilt:+.2f} zoom={zoom:+.2f}")
                    self._sent, self._sent_t = cmd[1:], time.monotonic()
                    self.moving = self._ctl is not None
                elif cmd[0] == "stop":
                    self._send(self._ctl.stop, "stop")
                    self.moving, self._sent = False, None
                    self._schedule_stop_repeats(now)
                elif cmd[0] == "home":
                    self._send(self._ctl.home, "home")
                    self.moving, self._sent = False, None
                if cmd[0] != "stop":
                    self._repeat_stops = []                     # a new move/home supersedes old stops
            elif self.moving and now - self._last_cmd_t > self.hold_s and self._ctl is not None:
                log.info("PTZ dead-man: no command for %.1fs -> stop", self.hold_s)
                self._send(self._ctl.stop, "stop (dead-man)")
                self.moving, self._sent = False, None
                self._schedule_stop_repeats(now)
            elif self._repeat_stops and now >= self._repeat_stops[0]:
                self._repeat_stops.pop(0)
                if self._connect():                             # reconnects if the last command failed
                    self._send(self._ctl.stop, "stop")
                    if self._ctl is None:                       # still failing: keep trying a few times
                        self._repeat_stops = [now + 0.5, now + 1.5, now + 3.0]

    def _schedule_stop_repeats(self, now: float):
        """A Stop can be lost (Wi-Fi) and a cheap camera may ignore the move timeout, so send it
        twice more shortly after, and retry if the first one failed outright."""
        self._repeat_stops = [now + 0.5, now + 1.2] if self._ctl is not None else [now + 0.5, now + 1.5, now + 3.0, now + 5.0]


def from_env(env: dict[str, str]) -> Optional[PTZService]:
    """Build a PTZService from CAMERA_* settings, or None if they are missing."""
    host, user, pw = env.get("CAMERA_HOST"), env.get("CAMERA_USER"), env.get("CAMERA_PASSWORD")
    if not (host and user and pw):
        return None
    port = int(env.get("CAMERA_ONVIF_PORT", 80))
    return PTZService(lambda: OnvifPTZ(host, port, user, pw), stop_on_connect=True)
