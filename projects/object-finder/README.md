# Object finder (stages 1–4: stream, detectors, benchmarks)

Goal of the whole project: say/type "find the mug" in a web app on the board and
the PTZ camera pans until the object is centred with a box around it. This
folder currently covers **live RTSP capture, two detectors and benchmarking**.
PTZ control, the web app and speech-to-text are not built yet; `ptz.py` and
`web.py` only define where they plug in.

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
  cli.py             snapshot | lookup-uri | detect | compare | benchmark
  ptz.py, web.py     interfaces/placeholders for later stages
tests/               credential-masking tests
setup.sh teardown.sh run.sh env.sh
requirements.in      top-level pins; requirements.txt = full freeze that installed on the board
models.txt           downloaded weights: name, URL, sha256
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
./run.sh serve                      # then open http://<board-ip>:8000/ on your laptop
./run.sh serve --host 127.0.0.1     # private: reach it via  ssh -L 8000:localhost:8000 arduino@<board>
./run.sh serve --detector yolo11n --queries chair laptop --port 8080
```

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
object is already in view it is reported at once. Otherwise the camera pans (pan 0.20, about 17 s end to
end) until the object is found, or until the sweeps are used up ("Not found").

- **What a rotation is on this camera.** The pan has hard end-stops and about 355 degrees of range, and the
  camera reports no position. The search therefore detects an end-stop from the video (the scene stops
  moving while a pan is commanded) and reverses there. Plan: one leg right to the first end, then 1 or 2
  full end-to-end passes (about 31 s or 49 s in total). Only the pan axis is swept, at the current tilt;
  something above or below that band is not seen.
- **Finding.** 2 consecutive detections at 0.35 confidence or more while moving, then the camera stops, waits
  for the picture to settle and the object must still be detected (0.30 or more) while stationary.
  Motion-blur false alarms are ruled out and scanning resumes (ignoring hits for 2 s to move past a look-alike).
  On success the camera stays where it stopped, with the object somewhere in view (not centred).
- **It cancels itself** on any manual PTZ action or the Stop search button, when no page has been open for
  10 s, or when the video stalls. It sends Stop each time, and the dead-man stop covers a crashed server.
- Measured on the real camera: laptop out of view, found in 6.9 s (0.9 while moving, 0.91 when stopped).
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

Each run appends one row to `results/benchmarks.csv`.
- **Code size**: all `src/**/*.py`.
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
- **FPS**: timed inferences ÷ wall time.

Harness tests (about 3 s, using a dummy workload):

```bash
.venv/bin/python -m unittest discover -s ../../common/tests -t ../..
.venv/bin/python -m unittest discover -s tests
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

| Detector | Avg latency | FPS | Peak RAM | Avg CPU |
|---|---|---|---|---|
| YOLO11n, ORT | 67.5 ms | 14.8 | 251 MB | 497 % |
| YOLO-World-s, ORT | 223.6 ms | 4.5 | 330 MB | 476 % |
| YOLO11n, PyTorch ref | 561.3 ms | 1.8 | 545 MB | 450 % |
| YOLO-World-s, PyTorch ref | 1493.7 ms | 0.7 | 1945 MB | 388 % |

Disk usage (root filesystem, MB used / available):
before setup 18162 / 35592 · after setup 20497 / 33257 (+2335) · after
teardown: see `../../docs/disk-*.txt`.

Known limitation of the stage-3 comparison: only a chair was in the camera's
view, so cup/laptop/tv/keyboard are unevaluated. Re-run `detect` + `compare`
with those objects in frame.
