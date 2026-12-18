# ventuno-q-lab

Hands-on experiments on an **Arduino VENTUNO Q** (Qualcomm Dragonwing IQ8, 8 cores, 16 GB, aarch64 Linux),
run on the **CPU** (no GPU, Docker or sudo; the NPU was tested in coding-agent but is not used). Each experiment is a self-contained *project* with the
same conventions, plus a shared measurement harness, so results from different projects can be compared in one
table and so one project can be deleted completely before the next one starts.

## Projects

| Project | What it is |
|---|---|
| [`projects/object-finder/`](projects/object-finder/README.md) | Say or type "find the chair"; a PTZ camera looks around until it sees one. Live RTSP, YOLO-World / YOLO11n detectors, an on-board speech model, a web app, benchmarks. **Start with its README** for the full guide: what it does, how it works, which models run when, how to set it up from a fresh clone, and how to start and stop it. |
| [`projects/coding-agent/`](projects/coding-agent/README.md) | A terminal coding agent on a local LLM (llama.cpp, Qwen3.5 9B/4B), fully offline on the CPU: reads, writes, edits and deletes files in a confined workspace via tool calls. Use it from a Mac with one command (`agent-here`) and a Claude Code-style terminal UI. **Status: proof of concept done (it built a 3-file company landing page in ~25 min), environment torn down.** Conclusion: works, but too slow on this CPU for a coding agent, and the NPU's ~3k-token context is too small for one; see its README for results, NPU findings and better-suited tasks. |
| [`projects/mini-fsd/`](projects/mini-fsd/README.md) | A "mini FSD" proof of concept: a ROS 2 (Jazzy) city with stop signs, traffic lights, crosswalk pedestrians and a rule checker. Drive it from a browser, or click a destination and let it self-drive with instant takeover, using either a rules-based driver or a small CNN trained in simulation by imitation + DAgger (numpy inference in ROS; built to move to a 3D sim). Also an Arduino App (mode on the LED matrix). Uses Docker for ROS (documented exception). **Status: rules driver 56/56 clean offline; learned driver 56/56 offline, 18/18 chained trips offline, 6/6 chained real-time ROS trips; streets can be closed mid-trip and FSD reroutes (10/10 real-time closure checks on both maps); `app start` works on the board; the current page has not been checked by eye, see its `NEXT_STEPS.md`.** |

## Repository layout

```
ventuno-q-lab/
  README.md                 this file: conventions + how to start a new project
  common/                   shared by every project
    harness.py              benchmark loop, process-tree RAM/CPU monitor, results-row builder, CSV writer
    ort_ops.py              count the GOPs a model really executes (ONNX Runtime profiler)
    tests/                  unit tests for the above
  projects/
    object-finder/          one folder per project (see "Project conventions")
  results/
    benchmarks.csv          one row per benchmark run, 16 columns, all projects together
    *.md                    reports that contain no images
  docs/
    disk-*.txt              disk usage before/after setup and teardown
```

## Project conventions

Every project follows the same rules. They exist because you delete a project's models and environment
before starting the next one, and because the board has limited disk.

1. **Everything heavy stays inside the project folder**: `.venv/`, `models/`, `.cache/` (pip, Hugging Face,
   Torch, Ultralytics settings and so on). `env.sh` points every tool's cache there. All three are gitignored.
2. **`setup.sh` is idempotent** and builds the whole environment: checks free disk first, creates the venv
   (without needing apt or sudo), installs the *pinned* requirements, downloads every model in `models.txt`
   and **verifies its sha256**, and does any one-time preparation (for example exporting to ONNX).
3. **`teardown.sh --yes`** removes `.venv`, `models` and `.cache` and prints the disk freed. It never touches
   source code, `results/`, `data/` or `.env`. Without `--yes` it only says what it would delete.
4. **No Docker, no sudo inside scripts.** If a project ever needs an apt package, list it in that project's README.
5. **Pins that really installed**: `requirements.in` lists top-level packages; `requirements.txt` is the full
   `pip freeze` of an environment that was built from it and tested.
6. **`models.txt`** has one line per downloaded file: `name  url  sha256`. Pin URLs to an exact revision when the
   host allows it; where a hash is not published, the hash recorded on first download is the pin.
7. **Secrets** (camera passwords and the like) live in the project's `.env` only (mode 600, gitignored). The
   committed `.env.example` holds placeholders only. Never log or print credentials; mask URLs.
8. **Small commits with clear messages.** Nothing is pushed unless you ask.

## Starting a new project

```bash
cd projects
cp -r object-finder my-next-project           # copy the scaffolding, then delete what you don't need
cd my-next-project
rm -rf .venv models .cache data .env src/object_finder tests/*   # keep setup.sh teardown.sh run.sh env.sh
```

Then:

1. Edit `env.sh`, `setup.sh` (names, the model-export step), `teardown.sh` (the sanity check that looks for
   `models.txt` and `src/`), `run.sh` and `.env.example`.
2. Write `requirements.in`, install, freeze into `requirements.txt`, and fill in `models.txt` with real hashes.
3. Write the code under `src/<package>/`. Keep modules separate (capture, model, control, web, ...) so pieces can be
   swapped without rewrites.
4. Add `tests/` (a cheap dummy-workload test for anything you benchmark) and a `README.md` for the project that
   explains what it does, how it works, the models used and when, setup, run, close, and troubleshooting
   (`projects/object-finder/README.md` is the template to follow).
5. Run `./setup.sh` on a clean checkout (after `./teardown.sh --yes`) before you rely on it: a clean rebuild
   is what finds unpinned dependencies.

Before starting a project, delete the previous project's environment: `cd projects/<old> && ./teardown.sh --yes`.

## The measurement harness (`common/`)

The harness measures any callable and writes a row in the shared format. Import it from a project's venv
(the project's `setup.sh` adds the repo root to the venv's path).

```python
import time
from common.harness import ResourceMonitor, run_benchmark, build_row, append_csv_row, code_size_kb, file_size_mb

mon = ResourceMonitor().start()               # start BEFORE loading the model so peak RAM includes the load
# ... load your model here ...

def my_inference(x):                          # the timed part
    ...

res = run_benchmark(my_inference, lambda: None,    # (step, get_input): only step() is timed
                    warmup=10, duration_s=60.0, monitor=mon)
mon.stop()

row = build_row("My project: thing", "My model", "CPU",
                code_kb=code_size_kb("src"), model_mb=file_size_mb("models/my_model.onnx"),
                peak_ram_mb=res.peak_rss_mb, avg_cpu=res.avg_cpu_percent,
                latency_ms=res.avg_latency_ms, fps_cv=res.fps,     # or tokens_s=..., gops=...
                notes="precision, input size, what was measured and how")
append_csv_row("results/benchmarks.csv", row)
```

`build_row` fills the derived columns the same way for every project: **ROM total** = code + model size,
**RAM % of total** = peak RAM / installed RAM, **Achieved TOPS** = GOPs / latency / 1000. Anything that does not
apply is written `n/a`; NPU utilisation is `0` for CPU-only work.

To count **GOPs per inference** for an ONNX model, profile one real inference and sum the multiply-accumulates:

```python
from common import ort_ops
so = ort_ops.profiling_options(threads=4, out_dir=".cache/ort_profile", tag="mymodel")   # no graph fusion, profile on
session = onnxruntime.InferenceSession("models/my_model.onnx", so, providers=["CPUExecutionProvider"])
session.run(None, inputs)
print(ort_ops.finish([session]).gops)         # 2 x MACs of Conv/MatMul/Gemm that actually ran
```

See `projects/object-finder/src/object_finder/detectors/onnx_yolo.py` (`count_ops`) for a worked use. The count
matched Ultralytics' own figure for YOLO11n within 2%. It does not count element-wise ops, softmax or
normalisation, and cannot count `Einsum` (it reports those as `uncounted`).

### The results file

`results/benchmarks.csv` has these columns: **Project, Main model(s), Backend, Code size (KB), Model size (MB), ROM total (MB),
Peak RAM (MB), RAM % of total, Avg CPU %, Avg latency (ms), FPS (CV), Tokens/s (LLM), GOPs per inference, Achieved TOPS,
NPU util %, Notes.** The writer refuses to append if the existing header differs, so the file cannot be silently
corrupted. Put precision, input size and caveats in `Notes`. Definitions of each column are in the
[object-finder README](projects/object-finder/README.md#benchmarks-and-results).

Tests: `projects/object-finder/.venv/bin/python -m unittest common.tests.test_harness common.tests.test_ort_ops`
(run from the repo root).

## Working with git

What is committed: source, scripts, `requirements*.txt`, `models.txt`, `.env.example`, `results/`, `docs/`.
What is **never** committed (gitignored): `.venv/`, `models/`, `.cache/` (contains the TLS private key), `data/`
(camera images, recordings) and `.env` (credentials).

### Publish this repository to a remote

```bash
cd ventuno-q-lab
git config user.name  "Your Name"            # this repo only; the existing identity is a placeholder
git config user.email "you@example.com"
# check nothing sensitive is in the history before the first push:
git log -p --all | grep -iE "CAMERA_PASSWORD=|password=" | sort -u     # expect only placeholders / "***" masks
git remote add origin <your-repo-url>
git push -u origin main
```

Notes:
- If you ever rewrite history (authors, messages), do it **before** the first push: nobody else has the old hashes yet.
- Keep `.env.example` free of real values; it is the file new users copy.
- `git clone` gives the code only. A fresh checkout needs your camera details in `.env` (`./setup.sh` creates it, empty, from `.env.example`) and
  `./setup.sh` (see the project README) before anything runs.

## Disk

The VENTUNO Q's disk is shared with everything else on it. Each project reports its footprint in its README.
Object-finder needs about 2.9 GB while installed and returns it all with `./teardown.sh --yes`; coding-agent needs
about 14 GB (models 12 GB) and is currently torn down. `docs/disk-*.txt`
records the before/after numbers.
