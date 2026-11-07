# Object finder

Say or type **"find the chair"** and a PTZ camera looks around the room until it sees one, then stops and
draws a box around it. Everything runs on the board's CPU. There is no cloud service, and your voice and
video never leave your network.

> Built and tested on an **Arduino VENTUNO Q** (Ubuntu 24.04, aarch64, Python 3.12, 8 cores, 16 GB) with a
> Wi-Fi **ONVIF PTZ camera**. The web page is opened from a laptop on the same network.

**Contents**
[What it does](#what-it-does) · [Quick start](#quick-start) · [Requirements](#requirements) ·
[Copy the repo and make it work in your environment](#copy-the-repo-and-make-it-work-in-your-environment) ·
[Using the app](#using-the-app) · [How it works](#how-it-works) · [Models: what is used and when](#models-what-is-used-and-when) ·
[Starting and closing the applications](#starting-and-closing-the-applications) · [Configuration reference](#configuration-reference) ·
[Benchmarks and results](#benchmarks-and-results) · [Tests](#tests) · [Troubleshooting](#troubleshooting) ·
[Security and privacy](#security-and-privacy) · [Known limitations](#known-limitations) · [Layout](#layout)

---

## What it does

1. A background thread reads the camera's **live RTSP video**, keeping only the newest frame.
2. An **object detector** runs on those frames. By default it is *open-vocabulary* (YOLO-World): you can ask
   for almost any word ("whiteboard", "mug", "plant"), not just a fixed list.
3. A **web page** (served by the board) shows the live annotated video. You type a request, or press
   **Speak** and say it.
4. If the object is not already in view, a **look-around search** pans the camera in short steps. It stops
   after each step to look at a *still* picture (detection is unreliable while the camera moves), and keeps
   going until it finds the object or has covered the whole pan range once or twice.
5. When it finds the object it **stops the camera** with the object in view and a box around it.

You can also steer the camera by hand (buttons / arrow keys) and switch detectors.

It does **not** (yet) centre the camera on the object. It stops with the object *somewhere* in view. The
offset from the frame centre is already computed and exposed (`dx`, `dy` in `/api/status`) for a future
centring step.

```
  Laptop browser                                        VENTUNO Q (everything below runs on its CPU)
  ┌──────────────────────────┐   HTTPS (self-signed)   ┌──────────────────────────────────────────────────┐
  │ type "find the chair"    │ ──────────────────────▶ │ web.py  HTTP/HTTPS server + FinderApp            │
  │ Speak  (mic -> 16 kHz PCM)│                         │   capture thread   <──── RTSP ───── PTZ camera   │
  │ live annotated video  <──┼────── MJPEG stream ──── │   detect worker    YOLO-World / YOLO11n (ORT)    │
  │ pan/tilt/zoom buttons    │                         │   SearchController  step-and-look, end-stops     │
  └──────────────────────────┘                         │   PTZService  ──── ONVIF ────▶ camera motors     │
                                                       │   SttService       Moonshine speech-to-text (ORT)│
                                                       └──────────────────────────────────────────────────┘
```

---

## Quick start

If the environment is already set up (see the next sections for a fresh copy):

```bash
cd ~/CV-Project/ventuno-q-lab/projects/object-finder
./run.sh                 # starts the web app; wait for the line  "object finder: https://<ip>:8000/"
```

Then, on your laptop, open the printed `https://` address. Your browser will warn that the certificate is
self-signed (it is generated on the board): choose **Advanced, then Proceed**. Allow the microphone when asked.

To stop it: press **Ctrl+C** in that terminal. More ways are in
[Starting and closing the applications](#starting-and-closing-the-applications).

---

## Requirements

| What | Needed | Notes |
|---|---|---|
| Board / computer | Linux, aarch64 tested | Tested only on the VENTUNO Q. x86-64 should work with the same code (see [porting](#porting-to-other-hardware)) but is untested. |
| Python | 3.12 with the `venv` module | The VENTUNO Q image has no `ensurepip`; `setup.sh` handles that without apt or sudo. |
| Tools | `bash`, `curl`, `git`, `openssl`, `sha256sum` | All present on the stock image. `openssl` makes the HTTPS certificate. |
| Disk | about **2.9 GB** used; `setup.sh` insists on 6 GB free | `.venv` 1.6 GB, `models` 0.86 GB, `.cache` 0.4 GB |
| RAM | about 0.6 GB typical, 1.6 GB after a new word | See [resource use](#resource-use-measured) |
| Network (setup only) | PyPI, download.pytorch.org, GitHub, Hugging Face, openaipublic.azureedge.net | Needed to install packages and download models. After setup the app runs offline except for the camera. |
| Camera | **ONVIF** PTZ camera with an **RTSP** stream on the same LAN | Pan is required. Tilt and zoom are used by the manual controls. |
| Laptop browser | Current Chrome, Edge, Firefox or Safari | Needs AudioWorklet and HTTPS (or `localhost`) for the microphone. |

No NPU, GPU, Docker, sudo or App Lab is used. No apt packages are required.

---

## Copy the repo and make it work in your environment

### 1. Get the code

```bash
git clone <your-repo-url> ventuno-q-lab
cd ventuno-q-lab/projects/object-finder
```

(If you are copying from another machine without git: copy the whole `ventuno-q-lab/` folder, but **not**
`.venv/`, `models/`, `.cache/`, `data/` or `.env`; they are rebuilt or are private.)

### 2. Find your camera

You need the camera's IP address, an ONVIF user/password, and ideally its RTSP URL.

```bash
# Optional: discover ONVIF cameras on the LAN (WS-Discovery). Prints the camera's address.
python3 - <<'PY'
import socket, uuid, re, time
msg = f'''<?xml version="1.0" encoding="UTF-8"?><e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope" xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing" xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" xmlns:dn="http://www.onvif.org/ver10/network/wsdl"><e:Header><w:MessageID>uuid:{uuid.uuid4()}</w:MessageID><w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To><w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action></e:Header><e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body></e:Envelope>'''
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(3); s.sendto(msg.encode(), ("239.255.255.250", 3702)); end = time.time() + 4
while time.time() < end:
    try: d, a = s.recvfrom(65535)
    except socket.timeout: break
    print(a[0], re.findall(r"XAddrs>([^<]+)<", d.decode(errors="ignore")))
PY
```

### 3. Create `.env` (private, never committed)

`./setup.sh` creates `.env` for you (empty, mode 600) the first time it runs. If you skip setup.sh:

```bash
cp .env.example .env
chmod 600 .env
```

Then open it and fill it in:

```bash
nano .env
```

Fill in `CAMERA_HOST`, `CAMERA_ONVIF_PORT` (usually 80), `CAMERA_USER`, `CAMERA_PASSWORD`. Leave
`CAMERA_RTSP_URL` as is for now; step 5 fills it in. `.env` is gitignored. `.env.example` is the committed
template and must keep placeholder values only.

### 4. Install everything

```bash
./setup.sh
```

It is **idempotent** (safe to re-run; it skips what is already done) and takes about 2.5 minutes on a fresh
board. It:

1. checks free disk (6 GB by default; `MIN_FREE_MB=3500 ./setup.sh` lowers the check),
2. creates `.venv` (without needing apt; pip comes from the official pip zipapp, pinned),
3. installs the exact pinned packages from `requirements.txt`,
4. downloads every model in `models.txt` and **verifies its sha256** (a mismatch aborts),
5. points Ultralytics' settings and every cache at project-local folders,
6. exports the YOLO models to ONNX and pre-computes the text embeddings for the default words.

Everything heavy lands inside this project folder (`.venv/`, `models/`, `.cache/`), so one command removes
it all later (see [Teardown](#teardown-delete-the-environment-keep-the-code)).

### 5. Get the camera's RTSP URL

```bash
./run.sh lookup-uri                 # lists the camera's stream profiles (passwords are masked)
./run.sh lookup-uri --write-env 0   # writes profile 0 (usually the main stream) into .env
```

If you already know your RTSP URL, put it in `.env` as `CAMERA_RTSP_URL=rtsp://user:pass@ip:554/path` instead.
(This camera's ONVIF reply puts the credentials in the query string, `?username=...&password=<hash>`;
masking handles both forms, so passwords never appear in logs.)

### 6. Check each piece

```bash
./run.sh snapshot        # saves a frame; prints resolution, FPS and frame age. Proves the camera link.
./run.sh detect --detector yolo11n --count 3    # proves the detector (saves boxes under data/annotated/)
.venv/bin/python -m unittest discover -s tests  # 52 unit tests, about 20 s
```

### 7. Run it

```bash
./run.sh
```

Open the printed `https://<board-ip>:8000/` on your laptop (same network).

### Porting to other hardware

What is specific to the VENTUNO Q + this camera, and what to change:

| Thing | Where | What to do elsewhere |
|---|---|---|
| CPU threads for inference | `OF_THREADS` (default 4) | 4 matches this board's four fast Cortex-A78C cores; the slower A55 cores made more threads *slower*. Set it to your fast-core count. |
| Package pins | `requirements.txt` is a freeze from aarch64 | On another architecture or Python, install from `requirements.in` instead (`pip install -r requirements.in`) and re-freeze. Untested off the VENTUNO Q. |
| PyTorch CPU build | `requirements.in` uses `torch==2.15.0+cpu` | Chosen because the plain aarch64 wheel on PyPI pulls in several GB of CUDA libraries. |
| Camera motion constants | top of `src/object_finder/search.py` | Pan speed 0.20, 3 s steps, and the end-stop test were measured on this camera. See [recalibrating](#recalibrating-for-a-different-camera). |
| Camera quirks | see [Known limitations](#known-limitations) | Pan range about 355 degrees with hard end-stops, no position feedback, ignores the move timeout. |

#### Recalibrating for a different camera

The search needs four facts about the camera. Measure them with the app's own tools: hold a pan for a fixed
time at several speeds and compare video frames (phase correlation on two frames gives the shift as a
fraction of the frame width). Then adjust the constants in `search.py`:

| Fact | This camera | Constant |
|---|---|---|
| Pan speed that is steady and not too fast | `0.20` is about 0.17 frame-widths/s; below 0.16 it falls to a very slow tier; 0.3 is too fast for detection | `SEARCH_PAN` |
| How far to move before stopping to look | about 0.5 frame-widths in 3 s (must be less than the field of view) | `STEP_S` |
| End-stop test | a whole step moved the scene by less than 0.08 frame-widths | `STEP_MIN_TRAVEL` |
| Whether Stop is honoured and the move timeout is not | Stop works; the move timeout is ignored | `PTZService` (`ptz.py`) |

---

## Using the app

Open `https://<board-ip>:8000/`.

**Find something**
- Type `find the whiteboard` (or `mug`, `chair, laptop and keyboard`, `where is the laptop`) and press **Find**.
- Or press **Speak**, say "find the chair", and stop talking. It stops listening about a second after you
  finish (or click Speak again to stop immediately). The words appear in the box and the search starts.
- Voice commands must begin with a trigger: *find, locate, look for, search for, where is, show me*
  (optionally preceded by *hey / please / can you*). Anything else only shows what was heard, because speech
  models invent words like "you" from background noise and those must never move a camera.

**Look-around search**
- The **Look around with the camera** box (on by default) makes Find / Speak pan the camera. Untick it to
  only change what is highlighted in the current view.
- Choose **1 or 2 rotations**. One rotation is one full end-to-end pass of the pan range.
- The bar under the form says what it is doing. **What the search did (log)** lists every stop, what was seen,
  near misses and false alarms. **Stop search** cancels it.

**Camera control**: hold ▲ ◀ ▶ ▼ or the arrow keys to move (release to stop), `+` / `-` to zoom, space to
stop, **Home** for the camera's home position. The speed slider defaults to 20%. This camera moves a lot per
hold, so use short presses. Any manual control cancels a running search.

**Detector** (dropdown): *YOLO-World* finds almost any word; *YOLO11n* is faster (about 15 detections/s vs
4.4) but only knows 80 everyday object types (COCO). Words YOLO11n cannot map are shown in orange.

**Panels**: the video (best match in green, others orange, a crosshair at the centre and a line to the
target), the target's offset from the centre, latency and stream stats, and every detection.

If nobody has the page open for 15 s, detection pauses (only video capture keeps running); a search
cancels itself after 10 s without a page.

---

## How it works

### The pieces

| Piece | File | What it does |
|---|---|---|
| Capture | `capture.py` | OpenCV + FFmpeg over **RTSP/TCP** in a background thread that keeps *only the latest frame* (no growing lag). Reconnects with back-off (1 s up to 15 s) if the stream drops. Reports capture FPS and frame age. This camera delivers about 17 fps at 1920x1080. |
| Detectors | `detectors/` | A common `Detector` interface: `detect(frame, queries) -> boxes, labels, scores`. ONNX Runtime backends (default) in `onnx_yolo.py`; PyTorch reference backends in `ultralytics_yolo.py` for benchmarking. |
| Web app | `web.py`, `web_ui.html`, `web_audio.js` | Standard-library HTTP(S) server. One worker thread owns capture + detector. Serves the page, an MJPEG stream with boxes drawn, JSON status, and the control endpoints. |
| PTZ | `ptz.py` | ONVIF `ContinuousMove` / `Stop` / `GotoHomePosition` via `onvif-zeep`. A service thread with safety features (below). Presets are never used. |
| Search | `search.py` | The look-around controller (state machine, below). |
| Speech | `stt.py`, `commands.py`, `web_audio.js` | Browser records and downsamples; the board transcribes with Moonshine; the text is parsed into queries. |
| HTTPS | `tls.py` | Makes a self-signed certificate with `openssl` in `.cache/tls/` (key mode 600), covering the board's addresses. |
| Measurement | `../../common/` | Shared benchmark harness and op counter (see [Benchmarks](#benchmarks-and-results)). |

### What happens when you say "find the chair"

1. **Browser**: the AudioWorklet records the mic, an energy-based end-pointer notices you stopped talking
   (noise floor from the first 0.3 s, ends after 1 s of quiet, gives up after 6 s of silence, caps at 10 s),
   audio is averaged down to **16 kHz mono 16-bit** and POSTed to `/api/stt`.
2. **Board, speech**: `SttService` checks length (0.3-15 s) and level (quiet mics are boosted), then Moonshine
   transcribes it (about 200 ms for 3 s of audio).
3. **Board, command**: `parse_voice` requires a trigger word and extracts the object names -> `["chair"]`.
4. **Board, detector**: the detect worker switches to those words. For YOLO-World, each new word is turned
   into a CLIP text embedding once (about 8-10 s the first time, cached afterwards).
5. **Board, search**: `SearchController` starts (below). It uses the detector's results and the PTZ service.
6. **Browser**: polls `/api/status` twice a second and shows the video, bar, log and target.

### The detector, frame by frame

Each frame (1920x1080) is letterboxed to 640x384, run through the ONNX model, and filtered (confidence 0.25,
NMS IoU 0.7). Detections are drawn on a 960-pixel-wide copy for the MJPEG stream. The detect worker publishes
each result with a counter and timestamp, which the search uses to know a detection is *fresh*.

YOLO-World takes its **text embeddings as a second model input** (up to **16 words** at once; unused slots are
zeroed). Changing the words therefore needs no re-export, only one CLIP text encoding per new word.

### The look-around search ("step and look")

```
 checking ──▶ scanning ──┬─▶ found      (object confirmed; camera stopped and verified still)
   │            │  ▲     ├─▶ not_found  (sweeps used up)
   │            ▼  │     ├─▶ cancelled  (manual control, Stop button, page closed)
   │         verifying   └─▶ error      (video stalled, detector stalled)
   └─ already in view? ─▶ found
```

1. **Check the current view** (2 fresh detections). If the object is there, done.
2. **Pan right** for about 3 s (about half a screen width), then **stop and look**: wait 0.8 s for the picture
   to settle, then examine 3 fresh detections at confidence 0.30 or more. A borderline sighting (0.25-0.30) gets 3
   more frames and is accepted if it appears in at least 4 of the 6 (a flickering look-alike is not).
3. Repeat until the **end-stop**. The camera reports no position, so an end-stop is detected from the video:
   a whole 3 s step that moved the scene by less than 0.08 frame-widths. Then it **reverses**.
4. The plan is one leg to the first end, then 1 or 2 full end-to-end passes (about 26 s per pass).
5. A strong detection *while moving* (2 in a row at 0.35 or more) stops the camera early and must then be
   confirmed on the still picture; blur false alarms are ruled out and scanning resumes, ignoring hits for 2 s
   so it moves past a look-alike.
6. **Found means the camera really stopped**: after a find it checks the video is still for 0.5 s and
   re-sends Stop if it sees movement.

Why steps and not one continuous sweep: detection on a moving picture is much worse (blur), so a continuous
sweep passed straight by objects. Scene motion is measured by phase correlation between consecutive frames.

### PTZ safety (important, measured on the real camera)

- This camera **ignores the 2-second timeout** on `ContinuousMove`. Left alone it pans to the end of its range.
  So safety is done in software: the page re-sends "move" while you hold a button; if no command arrives for
  1.2 s, the service sends **Stop**; every Stop is **repeated twice more** (and retried if it fails); the server
  sends a Stop **when it starts**, and **on shutdown** (Ctrl+C, `kill`, SSH hang-up).
- The one case software cannot cover is the server being killed with `kill -9` or losing power mid-pan. Then
  run `./run.sh ptz-stop`.

### Speech pipeline

Moonshine is an encoder-decoder speech model whose cost scales with the *length of the audio*; Whisper always
encodes a padded 30 s window, which made a 3 s command take 1.3-5.7 s here (see
[Models](#models-what-is-used-and-when)). The engine (`stt.py`) runs the encoder once, then decodes greedily
with a key-value cache, using only `onnxruntime` and `tokenizers`.

### Threads

| Thread | Role |
|---|---|
| main | HTTP/HTTPS server (one short-lived thread per connection, plus one per open MJPEG video) |
| `rtsp-capture` | reads the camera, keeps the latest frame |
| `detect-worker` | runs the detector on each new frame |
| `ptz` | sends ONVIF commands (they take 50-300 ms), de-duplicates, dead-man stop, Stop repeats |
| `search` | the look-around controller (one at a time; starts are serialised) |
| `stt-load` | loads and warms up the speech model at start-up |

---

## Models: what is used and when

| Model | Files (download -> runtime) | Purpose | Runtime |
|---|---|---|---|
| **YOLO-World-s v2** | `yolov8s-worldv2.pt` (25 MB) -> `yolov8s-worldv2-q16.onnx` (49 MB) | **Default detector.** Finds any word you give it (up to 16 at a time). | ONNX Runtime, CPU |
| **CLIP ViT-B/32 text encoder** | `clip/ViT-B-32.pt` (338 MB) | Turns words into the embeddings YOLO-World needs. | PyTorch (via Ultralytics), CPU |
| **YOLO11n** | `yolo11n.pt` (5.4 MB) -> `yolo11n.onnx` (10.6 MB) | Fast detector for the 80 COCO classes (chair, laptop, cup, tv, keyboard, ...). Also the benchmark baseline. | ONNX Runtime, CPU |
| **Moonshine base, int8** (default) | `moonshine/base/quantized/{encoder,decoder_model_merged}.onnx` + `moonshine/tokenizer.json` (about 64 MB) | Speech-to-text for the Speak button. | ONNX Runtime, CPU |
| Moonshine tiny / base, float / int8 | other folders under `models/moonshine/` | Alternatives for `--stt-model` / `--stt-precision` and the benchmark rows. | ONNX Runtime, CPU |
| PyTorch versions of the YOLO models | the same `.pt` files | **Benchmarks only** (`--detector yolo11n-torch`, `yolo-world-torch`): 6-8x slower here, kept to justify using ONNX Runtime. | PyTorch, CPU |

Not used: the NPU or GPU, Whisper (measured and rejected), any cloud API. The default `jfk.flac` is a
public-domain speech sample used only by the speech benchmark.

Licences (to my knowledge, check before redistributing): Moonshine and CLIP are MIT; Ultralytics code and the
YOLO11n / YOLO-World weights are AGPL-3.0 (or an Ultralytics enterprise licence).

### When each model is used

| Moment | What happens |
|---|---|
| `./setup.sh` | Downloads all models and checks their sha256. Exports `yolo11n.pt` and `yolov8s-worldv2.pt` to ONNX (PyTorch is used here). Runs CLIP once to cache embeddings for the default words (mug, chair, laptop, monitor, keyboard, cup, tv). |
| Server start | Moonshine loads in a background thread and does a warm-up (ready in a few seconds). The detector is loaded the first time a page asks for status. |
| Every frame (page open) | The selected detector (YOLO-World by default, about 220 ms; YOLO11n about 65 ms). CLIP is **not** involved. |
| A **new word** | CLIP's text encoder loads (about 8-10 s) and the embedding is cached in `.cache/text_embeddings/`. CLIP then stays in memory (about 1 GB). Seen words are instant. |
| Every Speak | Moonshine transcribes the recording (about 200 ms for 3 s). |
| Benchmarks | The model named on the command line, alone, for a timed run. |
| Idle | With no page open, nothing runs except video capture. |

### Resource use (measured)

On the VENTUNO Q with the default settings: the server uses about **590 MB** RAM and about **4.5 cores** of
CPU while a page is open (detection running, 4.4 detections/s), and about **0.45 cores** with no page (capture only).
A new word adds about 1 GB (CLIP). Start-up to "ready" takes 5-20 s.

---

## Starting and closing the applications

### Start

```bash
cd ~/CV-Project/ventuno-q-lab/projects/object-finder
./run.sh                      # foreground: logs appear in the terminal
```

To keep it running after you close your SSH session:

```bash
nohup ./run.sh > /tmp/object-finder.log 2>&1 &
tail -f /tmp/object-finder.log      # wait for the "object finder: https://..." line
```

Useful options: `./run.sh --port 8080`, `./run.sh --no-ptz` (view only), `./run.sh --no-stt`,
`./run.sh --host 127.0.0.1` (private to the board; use an SSH tunnel), `./run.sh --detector yolo11n`.
All options are in the [configuration reference](#configuration-reference).

### Close (normal)

| How it was started | How to stop it |
|---|---|
| Foreground terminal | Press **Ctrl+C**. It prints `shutting down: stopping search and camera...`, sends Stop to the camera and exits in about a second. |
| Background (`nohup ... &`, `setsid`) or another terminal | the `kill` command in the block below |

```bash
# stop whatever is listening on port 8000 (graceful: sends SIGTERM)
kill $(ss -ltnp | grep ':8000 ' | grep -o 'pid=[0-9]*' | cut -d= -f2)

ss -ltn | grep ':8000 '        # prints nothing once it has stopped
```

The server handles SIGTERM (`kill`), SIGINT (Ctrl+C) and SIGHUP (SSH disconnect) the same way: cancel any
search, stop the camera, close the video connection, exit.

> Avoid `pkill -f object_finder` from inside scripts or tool shells: the pattern can match the shell running the
> command itself. Finding the process by its port (above) is safer.

Closing the **browser tab** does not stop the server: detection pauses after 15 s and any search cancels
itself after 10 s, but the server stays up (and keeps the camera stream open). Stop the server as above.

### Close (emergency): the camera is still moving

If the server was killed with `kill -9`, crashed, or the board lost power while the camera was panning, the
camera may carry on to the end of its range (it ignores the move timeout). Either:

```bash
./run.sh ptz-stop             # sends Stop to the camera (takes a few seconds: it connects first)
```

or just start the server again: it sends a Stop as soon as it connects.

### Other things that may be running

| What | Stop it |
|---|---|
| `./run.sh benchmark ...`, `./run.sh benchmark-stt ...`, `./run.sh detect ...` | Ctrl+C |
| A second server on another port | find it with `ss -ltnp` and `kill` its pid |
| The unit tests | they start and stop their own temporary servers |

### Teardown: delete the environment, keep the code

```bash
./teardown.sh --yes
```

Removes `.venv/`, `models/` and `.cache/` and prints the disk space freed (about 2.9 GB). It never touches
the source, `results/`, `data/` or your `.env`. Run `./setup.sh` to rebuild. Without `--yes` it only prints what it
would delete. Do this before starting the next project to reclaim the space.

---

## Configuration reference

### `.env`

| Key | Meaning |
|---|---|
| `CAMERA_RTSP_URL` | Full RTSP URL including credentials (written by `lookup-uri --write-env`) |
| `CAMERA_HOST`, `CAMERA_ONVIF_PORT` | Camera address and ONVIF port (usually 80) for PTZ and URL lookup |
| `CAMERA_USER`, `CAMERA_PASSWORD` | ONVIF credentials |

Environment variables with the same `CAMERA_*` names override the file.

### Commands

```
./run.sh                     start the web app (same as: ./run.sh serve)
./run.sh serve [options]     web app
./run.sh ptz-stop            emergency: tell the camera to stop moving
./run.sh snapshot            save one frame; print resolution / FPS / frame age
./run.sh lookup-uri [--write-env N]    list ONVIF stream profiles (masked); store one in .env
./run.sh detect --detector D [--queries ...] [--count N]   detect on live frames, save images
./run.sh compare             YOLO11n vs YOLO-World on the saved snapshots
./run.sh benchmark --detector D           CV benchmark, appends a row to results/benchmarks.csv
./run.sh benchmark-stt --model M --precision P   speech benchmark, appends a row
```

Detectors `D`: `yolo11n`, `yolo-world` (ONNX Runtime) and `yolo11n-torch`, `yolo-world-torch` (PyTorch reference).

### `serve` options

| Option | Default | Meaning |
|---|---|---|
| `--host` | `0.0.0.0` | `127.0.0.1` makes it reachable only from the board (use an SSH tunnel) |
| `--port` | 8000 | |
| `--detector` | `yolo-world` | or `yolo11n` |
| `--queries` | `mug chair laptop` | words highlighted at start-up |
| `--conf`, `--imgsz` | 0.25, 640 | detection threshold and input size |
| `--no-ptz` | off | view only; never sends a camera command |
| `--no-https` | off | plain HTTP; **the browser then blocks the microphone** (except at `http://localhost`) |
| `--no-stt` | off | disable the microphone / speech |
| `--stt-model` | `base` | `tiny` or `base` |
| `--stt-precision` | `quantized` | `float` or `quantized` (int8) |
| `--stt-threads` | 4 | |
| `--save-audio` | off | keep each recording as `data/audio/voice-*.wav` (your voice is **not** stored otherwise) |

### Environment variables

| Variable | Meaning |
|---|---|
| `OF_THREADS` | ONNX Runtime threads for the detectors (default 4) |
| `MIN_FREE_MB` | free-disk check in `setup.sh` (default 6000) |
| `PYTHON` | interpreter `setup.sh` uses to create the venv (default `python3`) |

`env.sh` points pip, Hugging Face, Torch, Ultralytics and Matplotlib caches at `.cache/` and disables runtime
downloads and telemetry; `run.sh` and `setup.sh` source it.

### HTTP API

| Endpoint | Purpose |
|---|---|
| `GET /` | the page |
| `GET /stream.mjpg` | annotated live video |
| `GET /api/status` | detector, detections, target offset, FPS, camera, PTZ, search (state, log, best sighting) and speech state |
| `POST /api/find` `{"text":"find the mug","search":true,"rotations":2}` | set what to look for; optionally start the search |
| `POST /api/search/cancel` | stop a search |
| `POST /api/ptz` `{"action":"move","pan":0.2,"tilt":0,"zoom":0}` / `{"action":"stop"}` / `{"action":"home"}` | manual control (also cancels a search) |
| `POST /api/detector` `{"name":"yolo11n"}` | switch detector |
| `POST /api/stt?search=1&rotations=2` | body = raw 16 kHz mono PCM16 (`X-Sample-Rate` for other rates) |

---

## Benchmarks and results

Every benchmark appends one row to `../../results/benchmarks.csv` with the columns: **Project, Main model(s), Backend,
Code size (KB), Model size (MB), ROM total (MB), Peak RAM (MB), RAM % of total, Avg CPU %, Avg latency (ms),
FPS (CV), Tokens/s (LLM), GOPs per inference, Achieved TOPS, NPU util %, Notes.** Columns that do not apply are
`n/a`. The derived columns are computed in one place (`common/harness.py`, `build_row`) so every project
calculates them the same way.

```bash
./run.sh benchmark --detector yolo11n          # 10 warmup frames + 60 s timed on the live camera
./run.sh benchmark-stt --model base --precision quantized   # 10 warmup + 60 s timed, same clip repeatedly
./run.sh benchmark --detector yolo11n --dry-run --duration 10   # print a row without saving
./run.sh benchmark-stt --wav data/audio/voice-....wav --seconds 0   # use your own recording
```

| Column | Definition |
|---|---|
| Code size | sum of `src/**/*.py` when the row was measured (older rows show less code) |
| Model size | the weight files that model loads (YOLO-World includes the 338 MB CLIP file) |
| ROM total | code size + model size |
| Peak RAM | summed resident memory of the process and its children, sampled every 0.2 s from process start |
| RAM % of total | peak RAM / installed RAM (15,284 MB) |
| Avg CPU % | CPU time over the timed run (100 = one core); includes the RTSP decode thread for vision rows |
| Avg latency | one `detect()` or one transcription (not frame capture) |
| FPS (CV) | timed inferences / wall time (`n/a` for speech) |
| Tokens/s | speech decoder tokens / total transcription time (`n/a` for vision; not an LLM) |
| GOPs per inference | 2 x multiply-accumulates of Conv/MatMul layers actually executed, counted from ONNX Runtime's profiler with real tensor shapes (`common/ort_ops.py`); agrees with Ultralytics' figure for YOLO11n within 2% |
| Achieved TOPS | GOPs / latency (s) / 1000 |
| NPU util % | 0 (nothing runs on the NPU) |

Results on the VENTUNO Q (all CPU):

| Model | Latency | FPS / tok/s | Peak RAM | CPU | GOPs | TOPS |
|---|---|---|---|---|---|---|
| YOLO11n, ONNX Runtime | 67.5 ms | 14.8 fps | 251 MB | 497 % | 3.91 | 0.058 |
| YOLO-World-s, ONNX Runtime | 223.6 ms | 4.5 fps | 330 MB | 476 % | 19.21 | 0.086 |
| YOLO11n, PyTorch (reference) | 561.3 ms | 1.8 fps | 545 MB | 450 % | 3.91 | 0.007 |
| YOLO-World-s, PyTorch (reference) | 1493.7 ms | 0.7 fps | 1945 MB | 388 % | 19.21 | 0.013 |
| Moonshine tiny (float) | 118.2 ms | 59 tok/s | 388 MB | 525 % | 2.84 | 0.024 |
| Moonshine tiny (int8) | 130.5 ms | 54 tok/s | 234 MB | 523 % | 2.87 | 0.022 |
| Moonshine base (float) | 205.5 ms | 34 tok/s | 666 MB | 478 % | 7.06 | 0.034 |
| Moonshine base (int8) **(default)** | 200.3 ms | 35 tok/s | 318 MB | 479 % | 7.06 | 0.035 |

Notes: ONNX Runtime was 6-8x faster than PyTorch on this CPU (PyTorch also gets slower with more threads: the
slow A55 cores drag the parallel ops). The speech benchmark loops a 3 s clip of public-domain speech back to back,
so its CPU % is a continuous-load figure; real use is one short burst per command. The CV rows were migrated
to the 16-column layout from their original measurements and only GOPs was measured afterwards.

Camera: 1920x1080 H.264, advertised 25 fps but **17.1 fps** actually delivered; decoding costs about half a core.

---

## Tests

```bash
.venv/bin/python -m unittest discover -s tests          # 52 project tests, about 20 s
cd ../.. && projects/object-finder/.venv/bin/python -m unittest common.tests.test_harness common.tests.test_ort_ops
```

The project tests cover: credential masking, command parsing, the search controller against a **simulated
camera** (including a camera that is blind while moving, loses Stop commands, or ignores the move timeout),
the PTZ service, the speech endpoint over real HTTP and HTTPS, and the real Moonshine model on a sample clip.

`tests/audio_test.html` checks the browser's audio code (downsampling, silence detection) in a real browser
engine without a microphone:

```bash
firefox --headless --screenshot /tmp/audio.png "file://$PWD/tests/audio_test.html"   # then look at /tmp/audio.png
```

Not covered by automated tests: speech through a real microphone, and the page's layout and buttons in a browser.

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Page does not load / "connection reset" | Use the printed `https://` address. Wait for `object finder: https://...` in the log (5-20 s). Plain `http://` redirects to `https://`. |
| Browser certificate warning | Expected: the certificate is self-signed. Advanced, then Proceed. It is regenerated if the board's IP changes. |
| Speak is greyed out or says "secure pages only" | The page is on plain `http://`. Use `https://`, or an SSH tunnel and `http://localhost:8000`. Also check the browser's microphone permission. |
| "Speech model is still loading" | Wait a few seconds after start-up. |
| Speak: "Heard '...' - say 'find the ...'" | The text did not start with a trigger word. Say "find the chair". |
| `./run.sh snapshot` times out | Wrong RTSP URL or credentials, or the camera is off or on another network. Re-run `./run.sh lookup-uri --write-env 0`. Credentials are masked in all output. |
| No camera movement | Check the page says PTZ ready; the `.env` ONVIF user/password; `--no-ptz` not set. |
| Camera keeps moving after the server stopped | `./run.sh ptz-stop` (see above). |
| Searching finds nothing | See the **What the search did** log. In the dark the camera switches to black-and-white infrared and detection is much weaker. Objects at the very end of the pan range may only be partly visible. Try the typed word with the **YOLO-World** detector. |
| "Address already in use" | Another server is on port 8000. Run `ss -ltnp` and look for `:8000`, stop it (see "Close"), or use `--port`. |
| Detection seems to run with no page open | An old browser tab is still polling (it keeps polling a dead server and reconnects when it returns). Close it. |
| `setup.sh`: "not enough free disk space" | Free about 6 GB, or run `MIN_FREE_MB=3500 ./setup.sh` (it needs about 2.9 GB). |
| `setup.sh` checksum mismatch | A download was corrupt or the file changed upstream; re-run. Never edit `models.txt` hashes to make it pass. |
| A new word takes ~10 s | Expected the first time (CLIP loads and encodes it); it is cached afterwards. |

---

## Security and privacy

- **No login.** Anyone on your network who opens the address can view the camera, move it, and use the
  microphone endpoint. Use `--host 127.0.0.1` with an SSH tunnel for private use, or `--no-ptz` for view-only.
  Do not expose the port to the internet.
- **Camera credentials** live only in `.env` (mode 600, gitignored). Every logged URL is masked, including this
  camera's `?password=<hash>` form. **That hash is a login on its own, and for a weak password it is easy to
  reverse. Use a strong camera password.**
- **Self-signed HTTPS** protects the connection from casual snooping and enables the microphone; it does not
  prove the board's identity to your browser.
- **Voice**: audio is processed in memory and not stored unless you pass `--save-audio`. Nothing is sent to a cloud service.
- **Never commit** `.env`, `.venv/`, `models/`, `.cache/` (holds the TLS private key) or `data/` (camera images).
  They are gitignored.

---

## Known limitations

- It stops with the object in view but does **not centre** it.
- Only **pan** is searched, at the current tilt; an object above or below that band is not seen.
- This camera: pan range about 355 degrees with hard end-stops and **no position feedback**; speed comes in
  tiers (0.20 is steady, below about 0.16 is very slow, 0.3 is too fast to detect); it **ignores the move
  timeout**; it switches to infrared in low light, which hurts detection; 17 fps, not 25.
- Objects at the extreme end of the pan range can only be partly in view, so they are harder to confirm
  (the whiteboard in the test room).
- A full "not found" run takes about 55 s (1 rotation) or 80 s (2); finding something nearby takes 5-6 s.
- Speech through a real microphone and the page's layout have not been exercised by automated tests.
- Open-vocabulary detection can be wrong for unusual words (it may label a monitor as a laptop at about 0.3).
- Tested only on the VENTUNO Q.

---

## Layout

```
projects/object-finder/
  src/object_finder/
    capture.py         RTSP capture, latest frame only, reconnects
    config.py          .env loading, credential masking
    onvif_lookup.py    RTSP URI lookup via ONVIF (onvif-zeep)
    detectors/         base.py (interface), onnx_yolo.py (default), ultralytics_yolo.py (PyTorch reference), coco.py
    export_onnx.py     setup-time .pt -> .onnx export
    annotate.py        box drawing
    ptz.py             ONVIF PTZ + safety service
    search.py          look-around search controller + motion estimator
    stt.py             Moonshine speech-to-text + service
    commands.py        typed / spoken text -> queries
    web.py, web_ui.html, web_audio.js   web app
    tls.py             self-signed certificate
    cli.py, __main__.py, paths.py       command line, project-local paths
  tests/               unit tests + audio_test.html
  setup.sh teardown.sh run.sh env.sh
  requirements.in      top-level pins;  requirements.txt = full freeze of what installed
  models.txt           model name, URL, sha256
  .env.example         template (committed);  .env = your private copy (gitignored)
  data/                camera images and recordings you create (gitignored)
../../common/          shared benchmark harness + ONNX op counter (+ tests)
../../results/         benchmarks.csv and reports (committed)
../../docs/            disk-usage snapshots
```
