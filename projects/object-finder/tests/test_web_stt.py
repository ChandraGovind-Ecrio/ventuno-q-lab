"""/api/stt over real HTTP(S) with a fake camera, fake PTZ and either a stub or the real
speech model.  python -m unittest discover -s tests"""
import json
import ssl
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from object_finder import paths, tls, web
from object_finder.stt import SttBusy, SttError, SttNotReady, SttService, load_audio_file


class FakeCap:
    connected, frame_age_s = True, 0.1

    def latest(self):
        return None

    def stats(self):
        return {"connected": True}


class FakePTZ:
    def __init__(self):
        self.cmds = []

    def move(self, *a):
        self.cmds.append(("move",) + a)

    def stop(self):
        self.cmds.append(("stop",))

    def home(self):
        self.cmds.append(("home",))

    def state(self):
        return {"connected": True, "moving": False, "error": "", "last": ""}


class StubStt:
    def __init__(self, text="Find the whiteboard.", exc=None):
        self.text, self.exc = text, exc

    def transcribe_pcm(self, pcm, sr=16000):
        if self.exc:
            raise self.exc
        self.n_bytes, self.sr = len(pcm), sr
        return {"text": self.text, "ms": 123, "audio_s": 2.0, "tokens": 5, "encoder_ms": 50, "decoder_ms": 70}

    def state(self):
        return {"enabled": True, "ready": True, "error": "", "model": "stub", "last": None}


def serve_app(app, tls_files=None):
    srv = web._Server(("127.0.0.1", 0), web.make_handler(app))
    if tls_files:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(*map(str, tls_files))
        srv.tls_ctx = ctx
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def stop_server(srv):
    srv.shutdown()
    srv.server_close()


def post(port, path, body=b"", headers=None, scheme="http", ctx=None):
    req = urllib.request.Request(f"{scheme}://127.0.0.1:{port}{path}", data=body, method="POST",
                                 headers=headers or {"Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(req, timeout=10, context=ctx) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


PCM = (np.zeros(16000 * 2, "<i2") + 100).tobytes()        # 2 s of audio-shaped bytes


class TestSttEndpoint(unittest.TestCase):
    def make(self, stt, with_ptz=True):
        self.ptz = FakePTZ() if with_ptz else None
        self.app = web.FinderApp(FakeCap(), ptz=self.ptz, stt=stt)
        self.srv = serve_app(self.app)
        self.addCleanup(stop_server, self.srv)
        self.addCleanup(lambda: self.app.search and self.app.search.cancel("test over"))
        return self.srv.server_address[1]

    def test_find_command_starts_search(self):
        port = self.make(StubStt("Find the whiteboard."))
        code, j = post(port, "/api/stt?search=1&rotations=1", PCM, {"X-Sample-Rate": "16000"})
        self.assertEqual(code, 200, j)
        self.assertEqual(j["queries"], ["whiteboard"])
        self.assertTrue(j["search"])
        self.assertEqual(self.app._want_queries, ["whiteboard"])
        self.assertIn(self.app.search.status()["state"], ("checking", "scanning"))
        self.assertEqual(self.app.search.status()["legs"], 2)           # 1 + rotations

    def test_find_command_without_search_only_sets_queries(self):
        port = self.make(StubStt("find the chair"))
        code, j = post(port, "/api/stt?search=0", PCM)
        self.assertEqual((code, j["queries"], j["search"]), (200, ["chair"], False))
        self.assertEqual(self.app.search.status()["state"], "idle")

    def test_non_command_changes_nothing(self):
        port = self.make(StubStt("Thank you."))
        before = list(self.app._want_queries)
        code, j = post(port, "/api/stt?search=1", PCM)
        self.assertEqual(code, 200)
        self.assertIsNone(j["queries"])
        self.assertIn("find the", j["message"])
        self.assertEqual(self.app._want_queries, before)
        self.assertEqual(self.app.search.status()["state"], "idle")

    def test_empty_transcript(self):
        port = self.make(StubStt(""))
        code, j = post(port, "/api/stt", PCM)
        self.assertEqual(code, 200)
        self.assertIn("Didn't catch", j["message"])

    def test_error_mapping(self):
        for exc, want in [(SttBusy("busy"), 429), (SttNotReady("loading"), 503), (SttError("too short"), 400)]:
            port = self.make(StubStt(exc=exc))
            code, j = post(port, "/api/stt", PCM)
            self.assertEqual(code, want, j)
            self.assertIn("error", j)

    def test_bad_requests(self):
        port = self.make(StubStt())
        self.assertEqual(post(port, "/api/stt", b"")[0], 413)                           # no body
        try:                                                                            # too big: rejected with 413, or the
            self.assertEqual(post(port, "/api/stt", b"x" * 1_000_001)[0], 413)          # server hangs up mid-upload (also a
        except (BrokenPipeError, ConnectionError, urllib.error.URLError):               # rejection; which one is a timing race)
            pass
        self.assertEqual(post(port, "/api/stt", PCM, {"X-Sample-Rate": "99"})[0], 400)  # bad rate
        self.assertEqual(post(port, "/api/stt", PCM, {"X-Sample-Rate": "abc"})[0], 400)

    def test_disabled(self):
        port = self.make(None)
        self.assertEqual(post(port, "/api/stt", PCM)[0], 503)

    def test_search_requested_without_ptz_warns(self):
        port = self.make(StubStt("find the mug"), with_ptz=False)
        code, j = post(port, "/api/stt?search=1", PCM)
        self.assertEqual(code, 200)
        self.assertFalse(j["search"])
        self.assertIn("PTZ", j["warning"])

    def test_status_and_audio_js(self):
        port = self.make(StubStt())
        s = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status"))
        self.assertTrue(s["stt"]["enabled"])
        js = urllib.request.urlopen(f"http://127.0.0.1:{port}/audio.js").read().decode()
        self.assertIn("class MicRecorder", js)
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
        self.assertIn('id="mic"', html)
        self.assertIn('src="/audio.js"', html)


@unittest.skipUnless(tls.available(), "openssl not installed")
class TestTls(unittest.TestCase):
    def test_https_with_generated_certificate(self):
        with tempfile.TemporaryDirectory() as d:
            old = tls.TLS_DIR
            tls.TLS_DIR = Path(d)
            self.addCleanup(lambda: setattr(tls, "TLS_DIR", old))
            cert, key, ips = tls.ensure_cert()
            self.assertEqual(oct(key.stat().st_mode & 0o777), "0o600")
            self.assertEqual(tls.ensure_cert()[0].stat().st_mtime, cert.stat().st_mtime)   # reused, not regenerated
            app = web.FinderApp(FakeCap(), stt=StubStt())
            srv = serve_app(app, (cert, key))
            self.addCleanup(stop_server, srv)
            port = srv.server_address[1]
            ctx = ssl.create_default_context(cafile=str(cert))                               # trust only our cert
            code, j = post(port, "/api/stt?search=0", PCM, scheme="https", ctx=ctx)
            self.assertEqual((code, j["queries"]), (200, ["whiteboard"]))
            # plain HTTP to the TLS port gets a helpful redirect to https:// (not a dead connection)
            import http.client
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", "/some/path?x=1", headers={"Host": "board.local:8000"})
            r = c.getresponse()
            self.assertEqual(r.status, 301)
            self.assertEqual(r.getheader("Location"), "https://board.local:8000/some/path?x=1")
            c.close()
            # garbage / a client that connects and says nothing must not break the server
            import socket
            g = socket.create_connection(("127.0.0.1", port)); g.sendall(b"\x00\x01garbage\r\n\r\n"); g.close()
            idle = socket.create_connection(("127.0.0.1", port)); idle.close()
            code, j = post(port, "/api/stt?search=0", PCM, scheme="https", ctx=ctx)
            self.assertEqual(code, 200)                                                     # server still alive


REAL = paths.MODELS_DIR / "moonshine" / "base" / "quantized" / "decoder_model_merged.onnx"
CLIP = paths.MODELS_DIR / "samples" / "jfk.flac"


@unittest.skipUnless(REAL.exists() and CLIP.exists(), "run ./setup.sh first (models missing)")
class TestRealModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = SttService("base", "quantized", 2)
        cls.svc._ready.wait(60)

    def pcm(self, secs=3.0, gain=1.0):
        x = load_audio_file(CLIP, secs) * gain
        return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()

    def test_real_transcription(self):
        self.assertTrue(self.svc.ready, self.svc.error)
        r = self.svc.transcribe_pcm(self.pcm())
        self.assertIn("fellow americans", r["text"].lower())
        self.assertLess(r["ms"], 3000)

    def test_quiet_microphone_is_boosted(self):
        r = self.svc.transcribe_pcm(self.pcm(gain=0.03))
        self.assertIn("americans", r["text"].lower())

    def test_resampling_from_48k(self):
        x = load_audio_file(CLIP, 3.0)
        up = np.interp(np.linspace(0, len(x) - 1, len(x) * 3), np.arange(len(x)), x)
        r = self.svc.transcribe_pcm((up * 32767).astype("<i2").tobytes(), 48000)
        self.assertIn("americans", r["text"].lower())

    def test_rejects_bad_audio(self):
        with self.assertRaises(SttError):
            self.svc.transcribe_pcm(np.zeros(16000, "<i2").tobytes())            # silence
        with self.assertRaises(SttError):
            self.svc.transcribe_pcm(np.zeros(1000, "<i2").tobytes())             # too short
        with self.assertRaises(SttError):
            self.svc.transcribe_pcm(self.pcm(11.0) * 2)                          # > 15 s

    def test_end_to_end_over_http(self):
        app = web.FinderApp(FakeCap(), ptz=FakePTZ(), stt=self.svc)
        srv = serve_app(app)
        self.addCleanup(stop_server, srv)
        self.addCleanup(lambda: app.search.cancel("test over"))
        code, j = post(srv.server_address[1], "/api/stt?search=1", self.pcm())
        self.assertEqual(code, 200, j)
        self.assertIn("americans", j["text"].lower())
        self.assertIsNone(j["queries"])                         # not a "find ..." command -> nothing starts
        self.assertEqual(app.search.status()["state"], "idle")


if __name__ == "__main__":
    unittest.main()
