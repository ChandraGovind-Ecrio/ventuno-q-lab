"""KPI benchmark for the local LLM server: fixed prompt set at several context sizes -> results/benchmarks.csv.

  PYTHONPATH=src .venv/bin/python scripts/bench.py --model models/Qwen3-4B-Instruct-2507-Q4_0.gguf \
      --label "Qwen3-4B-Instruct-2507 Q4_0" --ctx 4096 8192 16384 32768

Fixed prompt set (same for every run): 3 short prompts (~20-40 tokens) and 3 "large file" prompts (sandbox.py + validate.py
from src/agent, ~2k tokens, three different instructions). Each is sent once, cold (cache_prompt=false), temperature 0,
max_tokens 64. Latency = time to first token (client side, includes prompt processing). Tokens/s = llama-server's own
predicted_per_second. Peak RAM = peak RSS of llama-server + peak RSS of this process (an upper bound; both included).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1]))
from common.harness import ResourceMonitor, append_csv_row, build_row, code_size_kb, file_size_mb  # noqa: E402

PORT = 8091
SHORT = [
    "Write a Python function that checks whether a string is a palindrome.",
    "In JavaScript, how do I remove duplicates from an array? Show one short example.",
    "Explain the difference between a list and a tuple in Python in two sentences.",
]
FILE = "\n\n".join(f"### {n}\n" + (HERE / "src/agent" / n).read_text() for n in ("sandbox.py", "validate.py"))
LARGE = [
    "Here are two Python files.\n\n" + FILE + "\n\nSummarize what each file does in three bullet points.",
    "Here are two Python files.\n\n" + FILE + "\n\nList two possible bugs or edge cases in this code, briefly.",
    "Here are two Python files.\n\n" + FILE + "\n\nWrite one unit test for the validate_args function.",
]


def mem_available_mb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024


def ask(prompt):
    body = {"messages": [{"role": "user", "content": prompt}], "stream": True, "cache_prompt": False,
            "temperature": 0, "max_tokens": 64, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0, ttft, timings, usage = time.monotonic(), None, {}, {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[5:])
            for ch in ev.get("choices", []):
                if ttft is None and (ch.get("delta", {}).get("content") or ch.get("delta", {}).get("reasoning_content")):
                    ttft = time.monotonic() - t0
            timings = ev.get("timings", timings)
            usage = ev.get("usage", usage)
    return {"ttft_ms": (ttft or time.monotonic() - t0) * 1000, "tg": timings.get("predicted_per_second", 0.0),
            "pp": timings.get("prompt_per_second", 0.0), "prompt_tokens": usage.get("prompt_tokens", 0),
            "gen_tokens": usage.get("completion_tokens", 0)}


def run_ctx(model, label, ctx, threads, csv, build, reps):
    if mem_available_mb() < 6000:
        print(f"SKIP ctx {ctx}: only {mem_available_mb():.0f} MB available"); return
    env = dict(os.environ, LLAMA_MODEL=str(model), LLAMA_CTX=str(ctx), LLAMA_THREADS=str(threads), LLAMA_PORT=str(PORT))
    agent_mon = ResourceMonitor().start()
    t_load = time.monotonic()
    srv = subprocess.Popen([str(HERE / "server/serve.sh")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mon = ResourceMonitor(srv.pid).start()      # start BEFORE the model loads so the peak includes loading
    try:
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except Exception:
                if srv.poll() is not None:
                    raise RuntimeError("llama-server exited during load")
                time.sleep(1)
        load_s = time.monotonic() - t_load
        time.sleep(5)
        idle_mb = mon.peak_rss_mb
        ask(SHORT[0]); ask(SHORT[1])             # two warm-ups (not timed): load the weights into cache, let the CPU clocks ramp
        res = []
        mon.mark_start(); agent_mon.mark_start()
        for rep in range(reps):
            for p in SHORT + LARGE:
                res.append(ask(p)); print(f"  ctx {ctx} rep {rep}: ttft {res[-1]['ttft_ms']:.0f} ms, tg {res[-1]['tg']:.1f}, pp {res[-1]['pp']:.1f}, "
                                           f"prompt {res[-1]['prompt_tokens']} tok, gen {res[-1]['gen_tokens']} tok", flush=True)
        cpu = mon.mark_stop()
        agent_mon.mark_stop()
        # agent_mon watches this process AND its children (llama-server), so it already is server + agent
        peak = agent_mon.peak_rss_mb
    finally:
        mon.stop(); agent_mon.stop(); srv.terminate()
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()
    short = [r for i, r in enumerate(res) if i % 6 < 3]
    large = [r for i, r in enumerate(res) if i % 6 >= 3]
    mean = lambda xs: sum(xs) / len(xs)
    med = lambda xs: sorted(xs)[len(xs) // 2] if len(xs) % 2 else sum(sorted(xs)[len(xs) // 2 - 1:len(xs) // 2 + 1]) / 2
    tt, tg = [r["ttft_ms"] for r in res], [r["tg"] for r in res]
    spread = (f"TTFT median {med(tt):.0f} ms (min {min(tt):.0f}, max {max(tt):.0f}); generation median {med(tg):.1f} tok/s "
              f"(min {min(tg):.1f}, max {max(tg):.1f}); {len(res)} requests ({reps} reps x 6 prompts)")
    notes = (f"{label.split()[-1]} GGUF; ctx {ctx}; {threads} threads pinned to the 4 A78C cores (0-3); llama.cpp {build}; "
             f"prompt set: 3 short (TTFT {mean([r['ttft_ms'] for r in short]):.0f} ms) + 3 large-file (~{large[0]['prompt_tokens']} tok, "
             f"TTFT {mean([r['ttft_ms'] for r in large]):.0f} ms); prompt processing {mean([r['pp'] for r in large]):.1f} tok/s; "
             f"{spread}; cold cache, temp 0, max 64 new tokens (mean {mean([r['gen_tokens'] for r in res]):.0f} generated); KV cache f16 allocated at load; load {load_s:.0f} s; idle RSS after load {idle_mb:.0f} MB; "
             f"peak RAM = server + bench process; deep-fill of the full context not measured")
    row = build_row("Offline coding assistant", label, "CPU", code_size_kb(HERE / "src"), file_size_mb(model),
                    peak, cpu, mean([r["ttft_ms"] for r in res]), tokens_s=mean([r["tg"] for r in res]), gops=None, npu_util=0, notes=notes)
    append_csv_row(csv, row)
    idle = build_row("Offline coding assistant (idle)", label, "CPU", code_size_kb(HERE / "src"), file_size_mb(model),
                     idle_mb, None, None, tokens_s=None, npu_util=0,
                     notes=f"model loaded, agent idle, nothing generating; ctx {ctx}; {label.split()[-1]} GGUF; llama.cpp {build}; RSS of llama-server only")
    append_csv_row(csv, idle)
    print(f"ctx {ctx}: peak {peak:.0f} MB, idle {idle_mb:.0f} MB, cpu {cpu:.0f}%, ttft {mean([r['ttft_ms'] for r in res]):.0f} ms, "
          f"tg {mean([r['tg'] for r in res]):.1f} tok/s", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--ctx", type=int, nargs="+", default=[4096])
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--csv", default=str(HERE.parents[1] / "results/benchmarks.csv"))
a = ap.parse_args()
build = subprocess.run([str(HERE / ".cache/llama.cpp/build/bin/llama-server"), "--version"], capture_output=True, text=True)
build = (build.stdout + build.stderr).split("version:")[1].split("\n")[0].strip().replace("(build ", "b").replace(", commit", " ").replace(")", "")
build = "v0.9.0 (" + build + "; zig/clang, -mcpu=generic+v8_2a+dotprod+fullfp16)"
for c in a.ctx:
    run_ctx(Path(a.model), a.label, c, a.threads, a.csv, build, a.reps)
