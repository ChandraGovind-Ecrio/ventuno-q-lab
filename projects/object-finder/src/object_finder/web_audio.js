// Microphone capture for the object finder (no dependencies).
// Records mono audio, ends the recording when you stop talking, converts to 16 kHz
// 16-bit PCM and hands it to a callback. Pure helpers are in AudioUtil / Endpointer so
// they can be tested without a microphone (tests/audio_test.html).
"use strict";

const AudioUtil = {
  // Average-downsample (box filter = crude anti-alias). Never upsamples.
  downsample(buf, inRate, outRate) {
    if (outRate >= inRate) return buf;
    const ratio = inRate / outRate, n = Math.floor(buf.length / ratio), out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const start = i * ratio, end = (i + 1) * ratio;
      let s = 0, c = 0;
      for (let j = Math.floor(start); j < end && j < buf.length; j++) {
        const w = Math.min(j + 1, end) - Math.max(j, start);
        s += buf[j] * w; c += w;
      }
      out[i] = c ? s / c : 0;
    }
    return out;
  },
  toPCM16(f32) {
    const o = new Int16Array(f32.length);
    for (let i = 0; i < f32.length; i++) {
      const v = Math.max(-1, Math.min(1, f32[i]));
      o[i] = v < 0 ? v * 32768 : v * 32767;
    }
    return o;
  },
  rms(f32) {
    if (!f32.length) return 0;
    let s = 0;
    for (let i = 0; i < f32.length; i++) s += f32[i] * f32[i];
    return Math.sqrt(s / f32.length);
  },
  concat(chunks) {
    let n = 0;
    for (const c of chunks) n += c.length;
    const out = new Float32Array(n);
    let o = 0;
    for (const c of chunks) { out.set(c, o); o += c.length; }
    return out;
  },
};

// Energy-based end-pointing. Feed it (rms, ms) per chunk; it answers "waiting" | "speech" | "done".
//   - the first `noiseMs` set the noise floor (quietest chunk, so speech that starts at once
//     doesn't poison it); speech = rms above clamp(3 x floor, minThreshold, maxThreshold)
//   - done: `endSilenceMs` of quiet after at least `minSpeechMs` of speech,
//           or nothing said within `waitMs`, or `maxMs` in total.
class Endpointer {
  constructor(o = {}) {
    this.noiseMs = o.noiseMs ?? 300;
    this.minThreshold = o.minThreshold ?? 0.012;
    this.maxThreshold = o.maxThreshold ?? 0.05;
    this.minSpeechMs = o.minSpeechMs ?? 250;
    this.endSilenceMs = o.endSilenceMs ?? 1000;
    this.waitMs = o.waitMs ?? 6000;
    this.maxMs = o.maxMs ?? 10000;
    this.t = 0; this.noiseMin = Infinity; this.threshold = this.minThreshold;
    this.speechMs = 0; this.quietMs = 0; this.started = false; this.reason = "";
  }
  push(rms, ms) {
    this.t += ms;
    if (this.t <= this.noiseMs) {
      this.noiseMin = Math.min(this.noiseMin, rms);
      this.threshold = Math.min(this.maxThreshold, Math.max(this.minThreshold, 3 * this.noiseMin));
      return "waiting";                       // calibration period: ignore as speech
    }
    if (rms > this.threshold) { this.speechMs += ms; this.quietMs = 0; if (this.speechMs >= this.minSpeechMs) this.started = true; }
    else if (this.started) this.quietMs += ms;
    if (this.started && this.quietMs >= this.endSilenceMs) { this.reason = "silence"; return "done"; }
    if (!this.started && this.t >= this.waitMs) { this.reason = "no-speech"; return "done"; }
    if (this.t >= this.maxMs) { this.reason = "max-length"; return "done"; }
    return this.started ? "speech" : "waiting";
  }
}

const WORKLET = `
class Cap extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(2048); this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) for (let i = 0; i < ch.length; i++) {
      this.buf[this.n++] = ch[i];
      if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice(0)); this.n = 0; }
    }
    return true;
  }
}
registerProcessor("pcm-capture", Cap);`;

// Records until the endpointer says "done" or stop() is called.
//   const r = new MicRecorder({onLevel(rms, state), onDone(pcm16, info), onError(msg)}); await r.start(); r.stop();
class MicRecorder {
  constructor(cb) { this.cb = cb; this.active = false; }
  static supported() {
    return !!(window.isSecureContext && navigator.mediaDevices && navigator.mediaDevices.getUserMedia
              && (window.AudioContext || window.webkitAudioContext) && window.AudioWorkletNode);
  }
  async start() {
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
      await this.ctx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      this.src = this.ctx.createMediaStreamSource(this.stream);
      this.node = new AudioWorkletNode(this.ctx, "pcm-capture");
      this.chunks = []; this.ep = new Endpointer(); this.active = true; this.finished = false;
      this.node.port.onmessage = e => this._chunk(e.data);
      this.src.connect(this.node);            // not connected to the speakers: no echo
      const mute = this.ctx.createGain(); mute.gain.value = 0;
      this.node.connect(mute).connect(this.ctx.destination);   // keeps the graph pulling
    } catch (e) {
      this._cleanup();
      this.cb.onError(e && e.name === "NotAllowedError" ? "Microphone permission was denied"
                      : "Could not start the microphone: " + (e && e.message || e));
    }
  }
  _chunk(f32) {
    if (!this.active) return;
    this.chunks.push(f32);
    const ms = 1000 * f32.length / this.ctx.sampleRate, level = AudioUtil.rms(f32);
    const state = this.ep.push(level, ms);
    this.cb.onLevel && this.cb.onLevel(level, state);
    if (state === "done") this.stop();
  }
  stop() {
    if (!this.active || this.finished) return;
    this.finished = true; this.active = false;
    const rate = this.ctx.sampleRate, reason = this.ep.reason || "stopped";
    const all = AudioUtil.concat(this.chunks);
    this._cleanup();
    const pcm = AudioUtil.toPCM16(AudioUtil.downsample(all, rate, 16000));
    this.cb.onDone(pcm, { seconds: pcm.length / 16000, reason, speech: this.ep.started, deviceRate: rate });
  }
  _cleanup() {
    try { this.node && this.node.disconnect(); this.src && this.src.disconnect(); } catch (_) {}
    try { this.stream && this.stream.getTracks().forEach(t => t.stop()); } catch (_) {}
    try { this.ctx && this.ctx.close(); } catch (_) {}
    this.active = false;
  }
}

if (typeof module !== "undefined") module.exports = { AudioUtil, Endpointer };
