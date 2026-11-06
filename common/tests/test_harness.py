"""Cheap tests for common.harness using dummy workloads (runs in ~3 s).

    python -m unittest common.tests.test_harness
"""
import csv
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from common import harness


def busy_ms(ms: float) -> None:
    end = time.perf_counter() + ms / 1000.0
    while time.perf_counter() < end:
        pass


class TestRunBenchmark(unittest.TestCase):
    def test_dummy_workload(self):
        calls = {"input": 0, "step": 0}

        def get_input():
            calls["input"] += 1
            time.sleep(0.002)          # "capture" cost: must NOT be in latency
            return 1

        def step(x):
            calls["step"] += 1
            busy_ms(5)

        r = harness.run_benchmark(step, get_input, warmup=3, duration_s=1.0)
        self.assertGreater(r.n, 50)
        self.assertEqual(calls["step"], r.n + 3)
        self.assertGreaterEqual(r.avg_latency_ms, 5.0)
        self.assertLess(r.avg_latency_ms, 6.5)            # excludes the 2 ms input
        self.assertAlmostEqual(r.fps, r.n / r.wall_s)
        self.assertLess(r.fps, 1000 / 6.5)                # but FPS includes it
        # A busy loop on one thread is ~100 % of one core (sleep lowers it).
        self.assertGreater(r.avg_cpu_percent, 50)
        self.assertLess(r.avg_cpu_percent, 130)
        self.assertGreater(r.peak_rss_mb, 1)


class TestResourceMonitor(unittest.TestCase):
    def test_child_process_memory_counted(self):
        mon = harness.ResourceMonitor(interval_s=0.05).start()
        base = mon.peak_rss_bytes
        child = subprocess.Popen([sys.executable, "-c",
                                  "b=bytearray(80*1024*1024); import time; time.sleep(1.0)"])
        child.wait()
        mon.stop()
        self.assertGreater(mon.peak_rss_bytes - base, 70 * harness.MB)


class TestCsv(unittest.TestCase):
    def test_append_and_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sub" / "b.csv"
            row = {c: i for i, c in enumerate(harness.CSV_COLUMNS)}
            harness.append_csv_row(p, row)
            harness.append_csv_row(p, row)
            rows = list(csv.reader(p.open()))
            self.assertEqual(rows[0], harness.CSV_COLUMNS)
            self.assertEqual(len(rows), 3)
            with self.assertRaises(ValueError):
                harness.append_csv_row(p, {"Project": "x"})

    def test_build_row_derived_columns(self):
        r = harness.build_row("P", "M", "CPU", code_kb=2048, model_mb=10.0, peak_ram_mb=1000,
                              avg_cpu=250, latency_ms=100.0, fps_cv=9.5, gops=50.0,
                              total_ram=10000.0, notes="n")
        self.assertEqual(list(r), harness.CSV_COLUMNS)
        self.assertEqual(r["ROM total (MB)"], "12.0")              # 2048 KB = 2 MB + 10 MB
        self.assertEqual(r["RAM % of total"], "10.00")
        self.assertEqual(r["Achieved TOPS"], "0.5000")             # 50 GOPs / 0.1 s = 500 GOPS
        self.assertEqual(r["Tokens/s (LLM)"], "n/a")
        self.assertEqual(r["NPU util %"], "0")
        r2 = harness.build_row("P", "M", "CPU", 1, 1, 100, 50, 10.0, total_ram=1000.0)   # no gops
        self.assertEqual(r2["Achieved TOPS"], "n/a")
        self.assertEqual(r2["GOPs per inference"], "n/a")

    def test_total_ram_is_plausible(self):
        self.assertGreater(harness.total_ram_mb(), 500)

    def test_sizes(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.py").write_bytes(b"x" * 2048)
            (Path(d) / "pkg").mkdir()
            (Path(d) / "pkg" / "b.py").write_bytes(b"x" * 1024)
            (Path(d) / "c.txt").write_bytes(b"x" * 4096)
            self.assertAlmostEqual(harness.code_size_kb(d), 3.0)
            self.assertAlmostEqual(harness.file_size_mb(Path(d) / "c.txt"), 4096 / harness.MB)


if __name__ == "__main__":
    unittest.main()
