"""On-board speech-to-text: Moonshine (Useful Sensors, MIT) via ONNX Runtime on CPU.

Why Moonshine and not Whisper: Whisper always encodes a padded 30 s window, so a 3 s
command costs about 1.3 s even on the fast cores with the best settings (faster-whisper
tiny.en int8: 1.3-3.2 s, base.en 5.7 s on this board). Moonshine's cost scales with the
actual audio length. Only onnxruntime + tokenizers are needed (both already installed).

Input: mono float32 samples at 16 kHz in [-1, 1], 0.1 s to 64 s.
Decoding: encoder once, then greedy decoding with a key-value cache (as in the
reference implementation, useful-moonshine-onnx).
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import paths

log = logging.getLogger(__name__)
SAMPLE_RATE = 16000
MODELS = paths.MODELS_DIR / "moonshine"
TOKENS_PER_SECOND_CAP = 6.5          # runaway-repetition guard (reference uses ~6 tok/s)
ARCH = {"tiny": dict(layers=6, heads=8, head_dim=36),
        "base": dict(layers=8, heads=8, head_dim=52)}


@dataclass
class SttResult:
    text: str
    tokens: int
    audio_s: float
    ms: float            # total transcription time (encoder + decoder + detokenise)
    encoder_ms: float
    decoder_ms: float


class MoonshineSTT:
    """Not thread-safe: use one instance per thread or guard calls with a lock."""

    def __init__(self, size: str = "tiny", precision: str = "quantized", threads: int = 4,
                 models_dir: Path = MODELS):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        if size not in ARCH:
            raise ValueError(f"size must be one of {sorted(ARCH)}")
        self.size, self.precision, self.threads = size, precision, threads
        d = Path(models_dir) / size / precision
        self.enc_path, self.dec_path = d / "encoder_model.onnx", d / "decoder_model_merged.onnx"
        tok = Path(models_dir) / "tokenizer.json"
        for p in (self.enc_path, self.dec_path, tok):
            if not p.exists():
                raise FileNotFoundError(f"{p} missing - run ./setup.sh")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self._enc = ort.InferenceSession(str(self.enc_path), so, providers=prov)
        self._dec = ort.InferenceSession(str(self.dec_path), so, providers=prov)
        self._enc_in = {i.name for i in self._enc.get_inputs()}
        self._dec_in = {i.name for i in self._dec.get_inputs()}
        self._tok = Tokenizer.from_file(str(tok))
        a = ARCH[size]
        self._layers, self._heads, self._hd = a["layers"], a["heads"], a["head_dim"]
        self.runtime = f"onnxruntime {ort.__version__}, {threads} threads"
        self.name = f"Moonshine {size} ({precision})"

    @property
    def weight_files(self) -> list[Path]:
        return [self.enc_path, self.dec_path, Path(MODELS) / "tokenizer.json"]

    def count_ops(self, audio: np.ndarray):
        """Operations executed to transcribe `audio` (encoder + every decoder step), via the ORT
        profiler with real shapes. Returns (OpCount, SttResult). See common/ort_ops.py."""
        import onnxruntime as ort
        from common import ort_ops
        saved = self._enc, self._dec
        cache = paths.CACHE_DIR / "ort_profile"
        self._enc = ort.InferenceSession(str(self.enc_path),
                                         ort_ops.profiling_options(self.threads, cache, "stt_enc"),
                                         providers=["CPUExecutionProvider"])
        self._dec = ort.InferenceSession(str(self.dec_path),
                                         ort_ops.profiling_options(self.threads, cache, "stt_dec"),
                                         providers=["CPUExecutionProvider"])
        try:
            res = self.transcribe(audio)
            return ort_ops.finish([self._enc, self._dec]), res
        finally:
            self._enc, self._dec = saved

    def transcribe(self, audio: np.ndarray) -> SttResult:
        audio = np.ascontiguousarray(audio, dtype=np.float32).reshape(1, -1)
        secs = audio.shape[1] / SAMPLE_RATE
        if not 0.1 < secs < 64:
            raise ValueError(f"audio must be 0.1-64 s long, got {secs:.2f} s")
        t0 = time.perf_counter()
        mask = np.ones_like(audio, dtype=np.int64)
        enc_in = {"input_values": audio}
        if "attention_mask" in self._enc_in:
            enc_in["attention_mask"] = mask
        hidden = self._enc.run(None, enc_in)[0]
        t1 = time.perf_counter()

        past = {f"past_key_values.{i}.{a}.{b}": np.zeros((0, self._heads, 1, self._hd), np.float32)
                for i in range(self._layers) for a in ("decoder", "encoder") for b in ("key", "value")}
        tokens, cur = [1], [[1]]                              # decoder start token
        max_len = max(8, int(secs * TOKENS_PER_SECOND_CAP))
        for i in range(max_len):
            use_cache = i > 0
            feed = dict(input_ids=np.asarray(cur, np.int64), encoder_hidden_states=hidden,
                        use_cache_branch=np.asarray([use_cache], dtype=bool), **past)
            if "encoder_attention_mask" in self._dec_in:
                feed["encoder_attention_mask"] = mask
            logits, *present = self._dec.run(None, feed)
            nxt = int(logits[0, -1].argmax())
            tokens.append(nxt)
            if nxt == 2:                                      # end of sequence
                break
            cur = [[nxt]]
            for k, v in zip(past.keys(), present):
                if not use_cache or "decoder" in k:
                    past[k] = v
        t2 = time.perf_counter()
        text = self._tok.decode(tokens, skip_special_tokens=True).strip()
        t3 = time.perf_counter()
        return SttResult(text, len(tokens) - 1, secs, (t3 - t0) * 1000,
                         (t1 - t0) * 1000, (t2 - t1) * 1000)


def pcm16_to_float(data: bytes) -> np.ndarray:
    """Little-endian int16 PCM bytes -> float32 in [-1, 1]."""
    if len(data) % 2:
        data = data[:-1]
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def load_audio_file(path: str | os.PathLike, seconds: Optional[float] = None) -> np.ndarray:
    """Decode a WAV/FLAC/etc. file to mono 16 kHz float32 (uses PyAV if available, else WAV only)."""
    p = str(path)
    if p.lower().endswith(".wav"):
        import wave
        with wave.open(p) as w:
            sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if width != 2:
            raise ValueError("only 16-bit WAV supported without PyAV")
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
        x = x.reshape(-1, ch).mean(1)
        if sr != SAMPLE_RATE:
            x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SAMPLE_RATE / sr)),
                          np.arange(len(x)), x).astype(np.float32)
    else:
        import av
        out = []
        with av.open(p) as c:
            rs = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
            for fr in c.decode(audio=0):
                for r in rs.resample(fr) or []:
                    out.append(r.to_ndarray().reshape(-1))
        x = np.concatenate(out).astype(np.float32)
    return x[: int(seconds * SAMPLE_RATE)] if seconds else x


class SttError(ValueError):
    """Bad or unusable audio (shown to the user)."""


class SttBusy(Exception):
    """A transcription is already running."""


class SttNotReady(Exception):
    """Model still loading or failed to load."""


class SttService:
    """Loads the model in the background (so the server starts at once) and serialises
    transcriptions. Audio is never written to disk unless `save_dir` is given."""
    MAX_S, MIN_S = 15.0, 0.3

    def __init__(self, size: str = "base", precision: str = "quantized", threads: int = 4,
                 save_dir: Optional[Path] = None):
        import threading
        self.size, self.precision, self.threads, self.save_dir = size, precision, threads, save_dir
        self.engine: Optional[MoonshineSTT] = None
        self.error = ""
        self.last: Optional[dict] = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        threading.Thread(target=self._load, name="stt-load", daemon=True).start()

    def _load(self):
        try:
            eng = MoonshineSTT(self.size, self.precision, self.threads)
            eng.transcribe(np.zeros(SAMPLE_RATE, np.float32) + 1e-4)       # warm-up
            self.engine = eng
            log.info("speech model ready: %s", eng.name)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            log.exception("speech model failed to load")
        self._ready.set()

    @property
    def ready(self) -> bool:
        return self.engine is not None

    def state(self) -> dict:
        return {"enabled": True, "ready": self.ready, "error": self.error,
                "model": self.engine.name if self.engine else f"Moonshine {self.size} ({self.precision})",
                "last": self.last}

    def transcribe_pcm(self, pcm: bytes, sample_rate: int = SAMPLE_RATE) -> dict:
        if not self.ready:
            raise SttNotReady(self.error or "speech model is still loading, try again in a few seconds")
        if not self._lock.acquire(blocking=False):
            raise SttBusy("still transcribing the previous recording")
        try:
            x = pcm16_to_float(pcm)
            if sample_rate != SAMPLE_RATE:
                x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SAMPLE_RATE / sample_rate)),
                              np.arange(len(x)), x).astype(np.float32)
            secs = len(x) / SAMPLE_RATE
            if secs < self.MIN_S:
                raise SttError(f"recording too short ({secs:.1f} s)")
            if secs > self.MAX_S:
                raise SttError(f"recording too long ({secs:.0f} s, max {self.MAX_S:.0f} s)")
            x = x - float(x.mean())
            peak = float(np.abs(x).max())
            if peak < 0.005:
                raise SttError("no sound picked up - check the microphone")
            if self.save_dir is not None:
                self._save(x)
            if peak < 0.3:                                    # quiet mic: lift to a sane level
                x = x * min(0.5 / peak, 20.0)
            r = self.engine.transcribe(x)
            out = {"text": r.text, "ms": round(r.ms), "audio_s": round(r.audio_s, 2), "tokens": r.tokens,
                   "encoder_ms": round(r.encoder_ms), "decoder_ms": round(r.decoder_ms)}
            self.last = out
            return out
        finally:
            self._lock.release()

    def _save(self, x: np.ndarray):
        import wave
        self.save_dir.mkdir(parents=True, exist_ok=True)
        path = self.save_dir / f"voice-{time.strftime('%Y%m%d-%H%M%S')}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        log.info("saved recording %s", path.name)
