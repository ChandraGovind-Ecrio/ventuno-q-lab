"""Reusable measurement harness shared by all ventuno-q-lab projects.

Pieces:
  * ResourceMonitor  - background sampler of RSS / CPU for a process *tree*
                       (the process plus all of its children).
  * run_benchmark    - warmup + fixed-duration timed loop around a callable;
                       only the callable is timed, input fetching is not.
  * append_csv_row   - appends one row to the shared results CSV with a fixed
                       column set, writing the header if the file is new.
  * code_size_kb / file_size_mb - size helpers for the CSV columns.

Only depends on psutil + the standard library so it can be reused by any
project without pulling in that project's ML stack.
"""
from __future__ import annotations

import csv
import os
import resource
import statistics
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import psutil

CSV_COLUMNS = [
    "Project",
    "Main model(s)",
    "Backend",
    "Code size (KB)",
    "Model size (MB)",
    "ROM total (MB)",
    "Peak RAM (MB)",
    "RAM % of total",
    "Avg CPU %",
    "Avg latency (ms)",
    "FPS (CV)",
    "Tokens/s (LLM)",
    "GOPs per inference",
    "Achieved TOPS",
    "NPU util %",
    "Notes",
]
NA = "n/a"

MB = 1024 * 1024


class ResourceMonitor:
    """Samples resident memory and CPU time of a process tree.

    * Peak RAM = max over samples of the summed RSS of the process and all
      live descendants, also cross-checked against getrusage(ru_maxrss) of the
      process itself so a short spike between samples is not missed.
    * CPU % is computed from cumulative CPU time deltas (user+system) between
      mark_start() and mark_stop(), divided by wall time. 100 % = one core.
    """

    def __init__(self, pid: Optional[int] = None, interval_s: float = 0.25):
        self.proc = psutil.Process(pid or os.getpid())
        self.interval_s = interval_s
        self.peak_rss_bytes = 0
        self.samples = 0
        self._procs: dict[int, psutil.Process] = {}
        self._dead_cpu_s: dict[int, float] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._mark: Optional[tuple[float, float]] = None
        self._window: Optional[tuple[float, float]] = None  # (cpu_s, wall_s)

    # -- tree bookkeeping ---------------------------------------------------
    def _tree(self) -> list[psutil.Process]:
        procs = [self.proc]
        try:
            procs += self.proc.children(recursive=True)
        except psutil.Error:
            pass
        # Reuse Process objects so pid reuse can't confuse us.
        out = []
        for p in procs:
            cached = self._procs.get(p.pid)
            if cached is None:
                self._procs[p.pid] = cached = p
            out.append(cached)
        return out

    def _sample(self) -> tuple[int, float]:
        """Return (tree RSS bytes, cumulative tree CPU seconds)."""
        rss = 0
        cpu = 0.0
        with self._lock:
            for p in self._tree():
                try:
                    with p.oneshot():
                        rss += p.memory_info().rss
                        t = p.cpu_times()
                        c = t.user + t.system
                    self._dead_cpu_s[p.pid] = c  # last known value
                    cpu += c
                except psutil.Error:
                    pass
            # Children that exited still count with their last known CPU time.
            live = {p.pid for p in self._tree()}
            cpu += sum(v for k, v in self._dead_cpu_s.items() if k not in live)
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            self.samples += 1
        return rss, cpu

    # -- lifecycle ----------------------------------------------------------
    def start(self) -> "ResourceMonitor":
        self._sample()
        self._thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._sample()

    def mark_start(self) -> None:
        """Begin the CPU-averaging window (e.g. start of the timed run)."""
        _, cpu = self._sample()
        self._mark = (cpu, time.monotonic())

    def mark_stop(self) -> float:
        """End the CPU window; returns average CPU % over it."""
        _, cpu = self._sample()
        if self._mark is None:
            raise RuntimeError("mark_start() was not called")
        c0, t0 = self._mark
        self._window = (cpu - c0, time.monotonic() - t0)
        return self.avg_cpu_percent

    @property
    def avg_cpu_percent(self) -> float:
        if not self._window or self._window[1] <= 0:
            return float("nan")
        return 100.0 * self._window[0] / self._window[1]

    @property
    def peak_rss_mb(self) -> float:
        # ru_maxrss is in KiB on Linux; covers spikes between samples (self only).
        self_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 \
            if self.proc.pid == os.getpid() else 0
        return max(self.peak_rss_bytes, self_peak) / MB


@dataclass
class BenchResult:
    latencies_ms: list[float] = field(default_factory=list)
    wall_s: float = 0.0
    warmup: int = 0
    avg_cpu_percent: float = float("nan")
    peak_rss_mb: float = float("nan")
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.latencies_ms)

    @property
    def fps(self) -> float:
        return self.n / self.wall_s if self.wall_s > 0 else float("nan")

    @property
    def avg_latency_ms(self) -> float:
        return statistics.fmean(self.latencies_ms) if self.latencies_ms else float("nan")

    def percentile_ms(self, q: float) -> float:
        if not self.latencies_ms:
            return float("nan")
        s = sorted(self.latencies_ms)
        return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]

    def summary(self) -> str:
        return (f"n={self.n} wall={self.wall_s:.1f}s fps={self.fps:.2f} "
                f"lat avg={self.avg_latency_ms:.1f} p50={self.percentile_ms(50):.1f} "
                f"p95={self.percentile_ms(95):.1f} ms cpu={self.avg_cpu_percent:.0f}% "
                f"peak_rss={self.peak_rss_mb:.0f} MB")


def run_benchmark(
    step: Callable[[Any], Any],
    get_input: Callable[[], Any] = lambda: None,
    warmup: int = 10,
    duration_s: float = 60.0,
    monitor: Optional[ResourceMonitor] = None,
    on_result: Optional[Callable[[Any, Any, float], None]] = None,
) -> BenchResult:
    """Run `warmup` untimed iterations, then iterate for `duration_s` seconds.

    Each iteration: x = get_input() (NOT timed), then step(x) (timed with
    perf_counter). FPS = timed iterations / wall time of the timed run.
    If a monitor is given, CPU % is averaged over the timed run only and the
    monitor's peak RSS (whole lifetime so far) is reported.
    """
    own_monitor = monitor is None
    if own_monitor:
        monitor = ResourceMonitor().start()
    res = BenchResult(warmup=warmup)
    for _ in range(warmup):
        step(get_input())

    monitor.mark_start()
    t_start = time.monotonic()
    deadline = t_start + duration_s
    while time.monotonic() < deadline:
        x = get_input()
        t0 = time.perf_counter()
        y = step(x)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        res.latencies_ms.append(dt_ms)
        if on_result:
            on_result(x, y, dt_ms)
    res.wall_s = time.monotonic() - t_start
    res.avg_cpu_percent = monitor.mark_stop()
    res.peak_rss_mb = monitor.peak_rss_mb
    if own_monitor:
        monitor.stop()
    return res


def append_csv_row(csv_path: os.PathLike | str, row: dict[str, Any],
                   columns: Iterable[str] = CSV_COLUMNS) -> None:
    """Append one row; create the file with a header if missing/empty.

    Refuses to append if an existing header differs (avoids silently
    corrupting the spreadsheet import).
    """
    columns = list(columns)
    missing = [c for c in columns if c not in row]
    unknown = [k for k in row if k not in columns]
    if missing or unknown:
        raise ValueError(f"row mismatch: missing={missing} unknown={unknown}")
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with path.open(newline="") as f:
            header = next(csv.reader(f), [])
        if header != columns:
            raise ValueError(f"{path} has a different header: {header}")
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerow(row)


def total_ram_mb() -> float:
    """Installed RAM as the kernel sees it (MemTotal), in MB."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / 1024.0
    return psutil.virtual_memory().total / MB


def build_row(project: str, models: str, backend: str, code_kb: float, model_mb: float,
              peak_ram_mb: float, avg_cpu: float, latency_ms: float, *,
              fps_cv: Optional[float] = None, tokens_s: Optional[float] = None,
              gops: Optional[float] = None, npu_util: Optional[float] = 0.0,
              notes: str = "", total_ram: Optional[float] = None) -> dict:
    """One results row with every derived column computed the same way for all projects.

    ROM total (MB)   = code size + model weights on disk (storage footprint of the project).
    RAM % of total   = peak RAM / installed RAM.
    Achieved TOPS    = GOPs per inference / latency (s) / 1000   (needs both).
    Inapplicable columns (FPS for a non-CV project, tokens/s for CV, ...) are written "n/a".
    """
    total = total_ram if total_ram is not None else total_ram_mb()

    def f(v, nd):
        return NA if v is None else f"{v:.{nd}f}"

    tops = gops / (latency_ms / 1000.0) / 1000.0 if gops and latency_ms else None
    return {
        "Project": project, "Main model(s)": models, "Backend": backend,
        "Code size (KB)": f(code_kb, 1), "Model size (MB)": f(model_mb, 1),
        "ROM total (MB)": f(code_kb / 1024.0 + model_mb, 1),
        "Peak RAM (MB)": f(peak_ram_mb, 0), "RAM % of total": f(100.0 * peak_ram_mb / total, 2),
        "Avg CPU %": f(avg_cpu, 0), "Avg latency (ms)": f(latency_ms, 1),
        "FPS (CV)": f(fps_cv, 2), "Tokens/s (LLM)": f(tokens_s, 1),
        "GOPs per inference": f(gops, 2), "Achieved TOPS": f(tops, 4),
        "NPU util %": f(npu_util, 0), "Notes": notes,
    }


def code_size_kb(root: os.PathLike | str, pattern: str = "*.py") -> float:
    """Sum of sizes of files matching `pattern` under `root` (recursive), KB."""
    root = Path(root)
    return sum(p.stat().st_size for p in root.rglob(pattern)
               if p.is_file() and "__pycache__" not in p.parts) / 1024.0


def file_size_mb(*paths: os.PathLike | str) -> float:
    return sum(Path(p).stat().st_size for p in paths) / MB
