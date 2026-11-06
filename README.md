# ventuno-q-lab

Experiments on an Arduino VENTUNO Q (CPU only). Each project keeps all of its heavy
artifacts (`.venv/`, `models/`, `.cache/`) inside its own folder, so it can be deleted
with its `teardown.sh --yes` before the next project starts.

| Path | What |
|---|---|
| `common/` | Reusable measurement harness: process-tree peak RAM / CPU %, warmup + timed benchmark loop, results CSV writer. Depends only on psutil. Tests: `python -m unittest common.tests.test_harness` |
| `projects/object-finder/` | Live RTSP + YOLO11n / YOLO-World detectors + benchmarks. See its README |
| `results/benchmarks.csv` | One row per benchmark run (spreadsheet columns) |
| `results/*.md` | Image-free reports (e.g. detector comparison) |
| `docs/disk-*.txt` | Disk usage snapshots before/after setup and teardown |
