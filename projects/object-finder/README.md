# Object finder

Say or type "find the chair" in a web app on the board and the PTZ camera looks around until
it sees one, with a box drawn around it. Built so far: live RTSP capture, two detectors
(YOLO11n, YOLO-World), benchmarks, the web app with PTZ controls, the look-around search,
and on-board speech-to-text (a mic button). Not built: centring the camera on the object.

Target: Arduino VENTUNO Q (Ubuntu 24.04 aarch64, Python 3.12, 4× Cortex-A78C +
4× Cortex-A55, 16 GB). CPU only. NPU/GPU, MCU and App Lab are not used.

## Layout

```
src/object_finder/
  capture.py         LatestFrameCapture: RTSP/TCP via OpenCV-FFmpeg, background thread,
                     latest frame only, auto-reconnect with backoff, fps + frame age
  onvif_lookup.py    optional: RTSP URI(s) from the camera via onvif-zeep
  config.py          .env loading, credential masking for every logged URL
  detectors/
    base.py          Detector interface: detect(frame, queries) -> Detections(boxes, labels, scores)
    onnx_yolo.py     DEFAULT backend, ONNX Runtime: YOLO11n (COCO) + YOLO-World-s (open vocab)
    ultralytics_yolo.py  PyTorch reference backend (same models, for comparison only)
    coco.py          COCO names + query synonyms (mug->cup, monitor->tv, ...)
  export_onnx.py     setup-time .pt -> .onnx export
  annotate.py        headless box drawing
  cli.py             snapshot | lookup-uri | detect | compare | benchmark | benchmark-stt | serve
  ptz.py             ONVIF PTZ + dead-man stop;  search.py  look-around search controller
  web.py, web_ui.html, web_audio.js   web app (stdlib HTTP/HTTPS, MJPEG, mic recorder)
  stt.py             Moonshine speech-to-text (ONNX Runtime) + SttService
  commands.py        typed/spoken text -> queries ("find the chair" -> ["chair"])
  tls.py             self-signed HTTPS certificate (needed for the browser microphone)
tests/               unit tests (41) + audio_test.html (browser audio logic, run in Firefox)
setup.sh teardown.sh run.sh env.sh
requirements.in      top-level pins; requirements.txt = full freeze that installed on the board
models.txt           downloaded weights: name, URL, sha256 (YOLO, CLIP, Moonshine, sample clip)
```

The shared measurement harness lives in `../../common/` (repo root).

## Why ONNX Runtime and not Ultralytics/PyTorch for inference

Both install cleanly on aarch64 (PyTorch from the CPU index; the default PyPI aarch64
wheel pulls in several GB of CUDA libraries). On this SoC, the torch CPU path is
**8× slower for YOLO11n and 6.7× slower for YOLO-World**, and it gets *worse*
with more threads (the A55 little cores slow down the parallel ops). ORT with
4 intra-op threads (one per A78C core) was the fastest setting tested. See
`results/benchmarks.csv`: the `PyTorch ref` rows were measured the same way.

Ultralytics/PyTorch is still installed. It is used at setup time to export ONNX,
for the CLIP text encoder when YOLO-World sees a word it hasn't encoded yet,
and as the `*-torch` reference detectors.

YOLO-World is exported with the **text embeddings as a second ONNX input**
(16 query slots, unused slots zeroed and masked). Changing queries therefore
needs no re-export: a new word costs one CLIP text encoding (CLIP is loaded
lazily, about 8 s the first time), and then its embedding is cached in
`.cache/text_embeddings/`. On a test image, both ONNX exports gave the same boxes
as Ultralytics (IoU ≥ 0.998, scores within ±0.01).

## Prerequisites

No apt packages are needed on the stock VENTUNO Q image: it has `python3`,
`curl`, `git` and `libgl1`. The image does **not** ship `python3-venv`/`python3-pip`
(no `ensurepip`), so `setup.sh` creates the venv with `--without-pip` and installs
a pinned pip from the official zipapp into `.venv`. If you'd rather use apt, the
alternative is `sudo apt install python3.12-venv`, but it is not required.

## Setup

```bash
cd projects/object-finder
cp .env.example .env && chmod 600 .env     # then fill in camera user/password
./setup.sh                                 # idempotent; ~2.3 GB, ~3 min on a fresh run
./run.sh lookup-uri                        # optional: list ONVIF stream profiles (masked)
./run.sh lookup-uri --write-env 0          # optional: store profile 0's URI in .env
```

`setup.sh` does the following: checks free disk (needs 6 GB by default; set
`MIN_FREE_MB` to change it), creates `.venv`, installs `requirements.txt`, downloads
`models.txt` entries and verifies their sha256, writes the Ultralytics settings
into `.cache/`, exports the ONNX models into `models/`, and pre-caches the
default query embeddings. Re-running it skips anything already in place.

Everything heavy stays in this folder: `.venv/`, `models/` and `.cache/` (pip,
HF, torch, Ultralytics settings, matplotlib, XDG cache). Camera snapshots go in
`data/`. All four are gitignored.

Note on this camera: its ONVIF URI carries credentials in the query string
(`?username=…&password=<hash>`). Masking covers both that form and `user:pass@`.

## Run

```bash
./run.sh snapshot                        # stage 1: save a frame, print resolution / FPS / frame age
./run.sh detect --detector yolo11n       # stage 2: 5 live frames -> data/snapshots/raw + data/annotated/yolo11n
./run.sh detect --detector yolo-world --queries mug chair laptop monitor keyboard
./run.sh compare                         # stage 3: both models on the same raw snapshots
                                         #   -> data/compare/*.jpg (side by side), results/object-finder-compare.md
```

Detectors: `yolo11n`, `yolo-world` (ONNX Runtime, default) and `yolo11n-torch`,
`yolo-world-torch` (PyTorch reference). `OF_THREADS` sets the ORT thread count
(default 4).

## Web app

```bash
./run.sh                          # start the web app (same as ./run.sh serve), then open https://<board-ip>:8000/
./run.sh serve                      # the same, spelled out
./run.sh serve --host 127.0.0.1     # private: reach it via  ssh -L 8000:localhost:8000 arduino@<board>
                                    #   (then open http://localhost:8000/ , which browsers treat as secure)
./run.sh serve --detector yolo11n --queries chair laptop --port 8080
./run.sh serve --no-https | --no-stt | --no-ptz   # turn features off
```

It serves **HTTPS** with a certificate made on the board (self-signed, stored in `.cache/tls/`),
because browsers only allow the microphone on secure pages. Your browser warns once
(Advanced, then Proceed). Typing the old `http://` address redirects to `https://` automatically
(or pass `--no-https` for plain HTTP, which blocks the microphone).

If the page won't load: start it from `projects/object-finder` with `./run.sh`, wait for the line
`object finder: https://<ip>:8000/` (about 15-20 s: camera connect + speech model load), and open exactly that
address. Plain `http://` to a TLS-only server used to return an empty reply, which browsers show as
"connection reset".

Type `find the mug` (also `chair, laptop and keyboard`, `where is the whiteboard`).
The page shows the annotated live view (best match in green, centre crosshair, line
to the target), the target's offset from frame centre, latency and stream stats.

- **YOLO-World** accepts any word (up to 16). A word it hasn't seen takes about 10 s
  once (CLIP loads and encodes it; the board then holds about 1 GB more RAM), then it is cached.
- **YOLO11n** is faster but only knows COCO classes; words it can't map (e.g. "whiteboard")
  are shown in orange. "mug" maps to COCO `cup`, "monitor" to `tv`.
- Detection **pauses** when no page is open (15 s), leaving only the capture thread (~45 % of a core).
- **No login.** With the default `--host 0.0.0.0` anyone on your network can view **and move**
  the camera. Use `--host 127.0.0.1` plus an SSH tunnel to keep it private, or `--no-ptz` for view-only.
- API: `GET /api/status`, `POST /api/find {"text": ...}`, `POST /api/detector {"name": ...}`,
  `POST /api/ptz {"action": "move"|"stop"|"home", "pan", "tilt", "zoom"}`, `GET /stream.mjpg`
  (search endpoints below).

### Voice (microphone)

Press **Speak** and say "find the chair" or "find the whiteboard". It stops listening when you
stop talking (or click again), transcribes on the board, and starts the same look-around search
as typing (honouring the "Look around" tick box). The transcript is put in the text box.

- **On-board and private.** Audio goes from your browser to the board only, is transcribed
  with Moonshine (ONNX Runtime, CPU) and is not stored (`--save-audio` keeps a WAV in `data/audio/`
  if you want recordings for benchmarking). No cloud service is used.
- **It needs a "find ..." trigger** ("find", "look for", "search for", "where is", "show me", with
  optional "hey/please/can you"). Speech models invent words like "you" or "thank you" from noise, and
  those must never start a camera search; anything else just shows what was heard.
- **Model.** `--stt-model base --stt-precision quantized` (default): about 200 ms for a 3 s command.
  `tiny` is faster and smaller, `float` is full precision (all four are in the results file).
- **Why not Whisper.** Whisper always encodes a padded 30 s window. Measured here (faster-whisper,
  int8): tiny.en 1.3 s for a 3 s clip at best (only when pinned to the fast cores; 2.9-3.3 s by default)
  and base.en 5.7 s, and tiny.en misheard the sample sentence. Moonshine scales with the audio length:
  0.12-0.21 s, and transcribed it correctly. (These Whisper numbers are from a quick probe, not the
  benchmark harness, so they are not in the results file.)
- **Browser requirements.** HTTPS (or localhost), a microphone permission, and a browser with AudioWorklet
  (current Chrome, Edge, Firefox, Safari). The recorder logic is tested in Firefox with
  `firefox --headless --screenshot out.png file:///.../tests/audio_test.html`; actual speech through a
  real microphone has not been tested.
- API: `POST /api/stt?search=1&rotations=2` with the raw 16 kHz mono 16-bit PCM as the body
  (header `X-Sample-Rate` for other rates). Returns the text, timings and, for a command, the queries.

### Camera control (PTZ)

The "Camera control" card moves the camera over ONVIF: hold a button (or arrow keys; `+`/`-` zoom;
space = stop) to move, release to stop. **Home** sends the camera to its own home position.
Presets are never used, so nothing saved on the camera is overwritten.

- Safety: every move carries a 2 s camera-side timeout, the page re-sends while you hold,
  and the server sends Stop if commands cease for 1.2 s (browser closed, Wi-Fi drop), on blur/tab hide,
  and on shutdown.
- **This camera moves a lot per hold** (about 1 s at 50 % speed swings the view across the room, and
  tilt reaches the ceiling in about 2 s), and speed is nonlinear. The slider defaults to 20 %;
  use short holds. Directions: right = +pan, up = +tilt, + = zoom in (measured on the camera).
- Auto-centring on a detected object is not built yet (the offset `dx`/`dy` it needs is already
  in `/api/status`).

### Look-around search

Tick **Look around with the camera** (on by default), choose 1 or 2 rotations, and press Find. If the
object is already in view it is reported at once. Otherwise the camera **steps and looks**: it pans for
about 3 s (roughly half a screen width), stops, checks the still picture for about 1.5 s (3 fresh
detections after the picture settles), and repeats, until the object is found or the sweeps are used up ("Not found"). Detection is much better on a
still picture than on a moving one, so this doesn't sweep past the object.

- **What a rotation is on this camera.** The pan has hard end-stops and about 355 degrees of range, and the
  camera reports no position. The search therefore detects an end-stop from the video (the scene stops
  moving while a pan is commanded) and reverses there. Plan: one leg right to the first end, then 1 or 2
  full end-to-end passes. A pass takes roughly 26 s (17 s of panning plus about six 1.5 s pauses and one
  extra step to notice the end; an estimate, only found cases were timed on the camera), so a "not found"
  run is about 55 s (1 rotation) or 80 s (2); finding it is faster (5-6 s when the object is nearby, 45 s
  when it sits at the far end of the pan range). Only the pan axis is swept, at the
  current tilt; something above or below that band is not seen.
- **Finding.** At every stop, 3 fresh detections are examined (0.30 confidence or more). A borderline
  sighting (0.25-0.30) gets a longer look (3 more frames) and is accepted if it shows in at least 4 of the
  6; a flickering look-alike is not. A strong
  detection while still moving (2 in a row at 0.35 or more) also stops the camera early, and must then be
  confirmed while stationary; blur false alarms are ruled out and scanning resumes (ignoring hits for 2 s to
  move past a look-alike). On success the camera stays where it stopped, with the object somewhere in
  view (not centred).
- **"Found" means the camera has really stopped.** After a find the search checks the video is still
  for 0.5 s and re-sends Stop if it sees movement, and the PTZ service itself repeats every Stop twice more
  (and retries one that failed). Tested on the real camera with the first Stop of every stop deliberately
  dropped: 4 of 4 searches found the laptop and the picture was still at "found".
- **Search log.** The page has a "What the search did" list (also `search.log` in `/api/status`): each stop
  and what was seen, near misses, false alarms, end-stops. The status bar shows the best sighting so far,
  and a "not found" message names the closest sighting. If it ever finds something and carries on, the log
  says why.
- **Objects at the edge of the pan range** (the camera's end-stops) can only be partly in view from the last
  reachable position, so they are harder to confirm; this was the case for the whiteboard in this room.
- **It cancels itself** on any manual PTZ action or the Stop search button, when no page has been open for
  10 s, or when the video stalls. It sends Stop each time, and the dead-man stop covers a crashed server.
- Measured on the real camera: laptop out of view, found in 6.9 s (0.9 while moving, 0.91 when stopped).
  With detection-while-moving switched off (so it can only find things at the stops): 3.2-3.3 s bursts,
  0.5-0.6 s pauses, laptop found at the 4th stop (0.63), 15.7 s.
  Pan 0.20 moves at about 0.17 frame-widths/s; speeds below 0.16 fall into a very slow tier, and 0.3 is
  too fast for reliable detection.
- API: `POST /api/find {"text": "...", "search": true, "rotations": 1|2}`, `POST /api/search/cancel`;
  progress is in `/api/status` under `search`.

## Benchmark

```bash
./run.sh benchmark --detector yolo11n        # 10 warmup frames + 60 s timed on the live stream
./run.sh benchmark --detector yolo-world
./run.sh benchmark --detector yolo11n --dry-run --duration 10   # print the row, don't write it
```

```bash
./run.sh benchmark-stt --model base --precision quantized   # speech-to-text: 10 warmup + 60 s timed
./run.sh benchmark-stt --wav data/audio/voice-....wav --seconds 0   # your own recording, whole clip
```

Each run appends one row to `results/benchmarks.csv` (16 columns: Project, Main model(s), Backend, Code size,
Model size, ROM total, Peak RAM, RAM % of total, Avg CPU %, Avg latency, FPS (CV), Tokens/s (LLM),
GOPs per inference, Achieved TOPS, NPU util %, Notes). Columns that don't apply are `n/a`. The shared
definitions live in `common/harness.py` (`build_row`), so every project computes them the same way.
- **Code size**: all `src/**/*.py` when the row was measured (so older rows show a smaller number).
- **ROM total**: code size + model weights on disk (the project's storage footprint).
- **RAM % of total**: peak RAM / installed RAM (15,284 MB).
- **GOPs per inference**: 2 x multiply-accumulates of Conv/MatMul layers actually executed for one
  inference (one frame, or one 3 s speech clip including every decoder step), counted from ONNX Runtime's
  profiler with real tensor shapes (`common/ort_ops.py`). It matches Ultralytics' own figure for YOLO11n
  to within 2 %. Element-wise ops, softmax and normalisation are not counted. INT8 models count the same ops.
- **Achieved TOPS**: GOPs per inference / average latency / 1000.
- **NPU util %**: 0, because nothing runs on the NPU (CPU only).
- **Tokens/s (LLM)**: for speech-to-text, decoder tokens / total transcription time (a speech decoder,
  not an LLM); `n/a` for vision. **FPS (CV)**: `n/a` for speech.
- **Code size** (details): all `src/**/*.py`.
- **Model size**: the weight files the detector loads. For YOLO-World this
  includes the 337.6 MB CLIP file, which is needed for open vocabulary; the
  Notes give the breakdown.
- **Peak RAM**: summed RSS of the process and its children, sampled every 0.2 s
  from process start, so model load is included.
- **Avg CPU %**: CPU-time delta over the timed run (100 = one core). It includes
  the RTSP decode thread; the cost of capture alone, measured for 5 s before the
  model loads, is in the Notes.
- **Avg latency**: the full `detect()` call (letterbox + inference + NMS), not
  frame capture.
- **FPS (CV)**: timed inferences ÷ wall time.
- The speech benchmark loops the same 3 s clip (the first 3 s of a public-domain JFK recording, real
  speech but not a "find" command) back to back for 60 s, so its CPU % is a continuous-load figure; real use
  is one short burst per command.

Tests:

```bash
.venv/bin/python -m unittest discover -s tests                       # project tests (41), ~12 s
.venv/bin/python -m unittest common.tests.test_harness common.tests.test_ort_ops   # from the repo root
```

## Teardown

```bash
./teardown.sh --yes     # removes .venv/ models/ .cache/ only, prints disk freed
```

It never touches `src/`, `results/`, `data/` or `.env`. Run `./setup.sh` to
rebuild everything.

## Measured on the board (2026-11-06)

Camera: 1920×1080 H.264 main stream. It advertises 25 fps but delivers
**17.1 fps** (the camera's own rate: decoding uses only ~50 % of one core and
frame age stays at 15–80 ms with no build-up). Capture RSS is about 134 MB.

| Model | Avg latency | FPS / Tokens/s | Peak RAM | Avg CPU | GOPs | Achieved TOPS |
|---|---|---|---|---|---|---|
| YOLO11n, ORT | 67.5 ms | 14.8 fps | 251 MB | 497 % | 3.91 | 0.058 |
| YOLO-World-s, ORT | 223.6 ms | 4.5 fps | 330 MB | 476 % | 19.21 | 0.086 |
| YOLO11n, PyTorch ref | 561.3 ms | 1.8 fps | 545 MB | 450 % | 3.91 | 0.007 |
| YOLO-World-s, PyTorch ref | 1493.7 ms | 0.7 fps | 1945 MB | 388 % | 19.21 | 0.013 |
| Moonshine tiny (float) | 118.2 ms | 59 tok/s | 388 MB | 525 % | 2.84 | 0.024 |
| Moonshine tiny (quantized) | 130.5 ms | 54 tok/s | 234 MB | 523 % | 2.87 | 0.022 |
| Moonshine base (float) | 205.5 ms | 34 tok/s | 666 MB | 478 % | 7.06 | 0.034 |
| Moonshine base (quantized) | 200.3 ms | 35 tok/s | 318 MB | 479 % | 7.06 | 0.035 |

The CV rows were migrated to the 16-column layout from their original measurements (nothing re-run);
only GOPs was measured afterwards. Their Code size is the smaller code of that time.

Disk usage (root filesystem, MB used / available): before the first setup 18162 / 35592. A fresh setup
with everything (detectors + speech) uses about 2.8 GB: .venv 1.6 GB, models 859 MB, .cache 419 MB
(see `../../docs/disk-*.txt`). Teardown returned the disk to 18220 used.

Known limitation of the stage-3 comparison: only a chair was in the camera's
view, so cup/laptop/tv/keyboard are unevaluated. Re-run `detect` + `compare`
with those objects in frame.
