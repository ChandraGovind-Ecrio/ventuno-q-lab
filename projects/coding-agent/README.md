# coding-agent

A small **terminal coding agent that runs fully offline** on the Arduino VENTUNO Q (Qualcomm Dragonwing IQ8, 8 cores,
16 GB, aarch64 Linux). You type a plain-English request ("create a landing page", "add a dark mode toggle to app.js",
"delete the old backup files"); a local LLM reads, writes, edits and deletes files in one workspace folder, using tool
calls. Everything runs on the **CPU**; no cloud API, no NPU, no MCU, no App Lab.

It is Claude-Code-like in spirit, not in strength: it is a 4-9 billion parameter model on a 4-core CPU. Expect minutes,
not seconds, per multi-file task (see [Measured results](#measured-results)).

## Contents

1. [How it works](#how-it-works)
2. [Models used and when](#models-used-and-when)
3. [Setup from a fresh clone](#setup-from-a-fresh-clone)
4. [Run on the board](#run-on-the-board)
5. [Run from your Mac (files on the Mac, compute on the board)](#run-from-your-mac)
6. [Safety and robustness](#safety-and-robustness)
7. [Measured results](#measured-results)
8. [Findings that shaped the design](#findings-that-shaped-the-design)
9. [Not verified / known limits](#not-verified--known-limits)
10. [Closing, teardown, disk](#closing-teardown-disk)
11. [Troubleshooting](#troubleshooting)
12. [Layout](#layout)

## How it works

```
 you  ->  python -m agent  --(OpenAI chat API, tools)-->  llama-server  (127.0.0.1 only, CPU, prompt cache on)
              |  validate tool call, confirm, run                 |
              v                                                   v
        workspace/ (confined)                              GGUF model in RAM
```

* **Model server**: llama.cpp `llama-server`, built from source by `setup.sh` (tag in `server/llama.cpp.tag`, source
  sha256 in `server/llama.cpp.sha256`). The board has no gcc/cmake and we use no sudo, so the build uses pip-installed
  `cmake`, `ninja` and `ziglang` (zig is the C/C++ compiler). Flags: `-mcpu=generic+v8_2a+dotprod+fullfp16`,
  `GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`, `LLAMA_CURL=OFF`, static, Release. The SoC has dot-product and FP16, no
  i8mm/SVE/bf16. Started by `./serve.sh`: `--jinja` (native tool-call chat templates), prompt caching /
  `--cache-reuse 256`, `--parallel 1`, `-lm none` (see findings), pinned to **cores 0-3 (the four Cortex-A78C)** with 4 threads.
* **Agent** (`src/agent/`, standard library only): `loop.py` is the model -> validate -> (confirm) -> tool -> feed back loop;
  `tools.py` the six tools; `sandbox.py` path confinement and trash; `validate.py` argument schemas; `llm.py` the
  streaming chat client; `textcalls.py` recovers tool calls a model wrote as plain text; `log.py` the transcript.
* **Tools**: `list_dir`, `read_file`, `write_file`, `edit_file` (exact string replacement, must match exactly once),
  `delete_file`, `search_text`. There is **no shell tool** in v1 (so it cannot run tests or a dev server).

## Models used and when

All Q4_0 GGUF, all in `models.txt` with pinned URL and sha256 (setup verifies every one).

| Model | Size | Role | Why |
|---|---|---|---|
| **Qwen3.5-9B** | 5.4 GB | **default** (`./serve.sh`) | cleanest code of the three on both test tasks; ~6.3 GB server RAM at 8k context |
| **Qwen3.5-4B** | 2.6 GB | fast option (`./serve.sh 4b`) | fastest on the create task (207 s vs 368 s); ~3.6 GB RAM |
| Qwen3-4B-Instruct-2507 | 2.4 GB | benchmark baseline (rows in `results/benchmarks.csv`) | first model with native tool calls; its dark-mode result was worse than Qwen3.5's |
| Qwen2.5-Coder-3B-Instruct | 1.8 GB | NPU experiments only | only coder model that loaded on the NPU; no native tool calls |

Tried and removed (still listed, commented, in `models.txt`): Qwen2.5-Coder 14B Q4_K_M (~2-2.7 tok/s, unusable),
Qwen2.5-Coder 7B Q4_K_M / Q4_0 (5.5 / 3.4 tok/s, no native tool calls). Qwen3.5 thinks before every tool call; the
client turns that off (`chat_template_kwargs: enable_thinking=false`), which roughly halves a step's time.

## Setup from a fresh clone

Needs: Linux aarch64, `python3` (3.12 tested; `ensurepip` is not required), `curl`, about **12 GB free disk** to
build and download everything (the project uses ~17 GB while installed, see [Closing](#closing-teardown-disk)), internet
for the one-time download. No sudo, no Docker, no apt packages for the CPU path.

```bash
git clone <repo> && cd ventuno-q-lab/projects/coding-agent
./setup.sh        # idempotent: disk check, venv, pinned requirements, llama.cpp build (a few minutes), model downloads + sha256
```

Verified by a clean rebuild: see [Clean rebuild proof](#clean-rebuild-proof).

## Run on the board

```bash
./serve.sh            # terminal 1: Qwen3.5-9B on 127.0.0.1:8080 (./serve.sh 4b for the fast model; LLAMA_CTX=16384 ./serve.sh for more context)
./run.sh --workspace ./workspace          # terminal 2: the REPL; asks y/n before write/edit/delete
./run.sh --workspace ./workspace --auto   # skip the questions
```

The REPL is plain: type a request, the agent works and prints every tool call with a one-line result, then waits for
the next one. `exit` or Ctrl-D quits. The first request of a session is the slowest (the system prompt and tool
definitions, ~1.2k tokens, are read once at ~15-30 tokens/s; later turns reuse the prompt cache).
Transcripts (prompts, tool calls, results, token counts, timings, retries, and per prompt tool calls / retries / wall
time) go to `logs/session-*.jsonl`, outside the workspace.

## Run from your Mac

Goal: the request goes to the board, the code lands in a folder **on your Mac**. Only model requests travel; the tools
run on the Mac against your local folder. The server stays bound to the board's loopback and is reached through an SSH
tunnel, so nothing is exposed on your network.

```bash
# board:   ./serve.sh                       (leave running)
# Mac:     clone the repo (or copy projects/coding-agent/src/agent and scripts/), then
scripts/mac_connect.sh arduino@<board-address> ~/code/my-project          # add --auto to skip confirmations
```

Needs only `python3` on the Mac. **This path has not been tested end to end** (see limits); the agent itself only
needs `http://127.0.0.1:8080` to answer, which is what the tunnel provides. With VS Code Remote-SSH you can also just
run `./run.sh` in the board's integrated terminal and watch the files appear in the Explorer.

## Safety and robustness

* **Workspace confinement**: every path is resolved with `realpath` inside the workspace. `../` escapes, absolute paths
  outside, sibling-prefix tricks (`/ws-evil`) and symlinks pointing out are rejected (tests for each).
* **Confirmation**: write/edit/delete show a short diff or summary and ask y/n; read-only tools never ask; `--auto` skips.
* **Recoverability**: deletes, overwrites and edits first move/copy the old file to
  `workspace/.agent-trash/<timestamp>/<path>`; the model cannot touch that folder.
* **Malformed tool calls**: unknown tool, broken JSON, wrong argument names/types are answered with a clear error and
  retried, capped at 3 bad calls in a row. Calls written as text are recovered (`textcalls.py`, known tool names only).
  An empty reply is counted and retried.
* **Loop limits**: 20 model calls per prompt (`--max-steps`), 3 identical calls stop the prompt, tool output is
  truncated with a notice, Ctrl-C rolls the prompt back, server errors are reported instead of crashing.
* **Context budget**: the estimate is calibrated from the server's token counts; at ~75% old tool output is dropped, at ~85%
  the oldest exchange is dropped, and a warning is printed.

## Measured results

`results/benchmarks.csv` (shared harness `common/harness.py`, columns fixed). Qwen3-4B-Instruct-2507 Q4_0, 4 threads on
the A78C cores, llama.cpp v0.9.0, 12 requests per context size (3 short + 3 large-file prompts, 2 reps, cold cache):

| Context | Peak RAM | % of RAM | Idle RAM (loaded) | Mean TTFT | Mean generation |
|---|---|---|---|---|---|
| 4k | 5,394 MB | 35% | 5,078 MB | 21.6 s | 7.7 tok/s |
| 8k | 5,970 MB | 39% | 5,655 MB | 21.4 s | 6.4 tok/s |
| 16k | 7,123 MB | 47% | 6,808 MB | 21.1 s | 7.5 tok/s |
| 32k | 9,428 MB | 62% | 9,112 MB | 19.8 s | 8.6 tok/s |

These rows were measured with the default mmap loading (`-lm auto`); `serve.sh` now defaults to `-lm none`, which
used ~1.8 GB less RAM in one check (Qwen3.5-4B: 3.4 GB vs ~5.2 GB for the Qwen3-4B). The averages mix two populations:
short prompts (~25 tokens) reach the first token in ~0.7 s; large-file prompts (~1,100 tokens) take 36-54 s because
prompt processing runs at only ~20-30 tokens/s. RAM grows ~0.144 MB per context token for this model. **Not
benchmarked**: Qwen3.5-4B / 9B (skipped to spare the board), the deeper-fill case, and context beyond 32k.

Real-task comparison (one run each, temperature 0.2; quality judged by reading the files, not in a browser):

| | Qwen3-4B-2507 | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|---|
| Create a 3-file site: wall time / calls / retries | 332 s / 4 / 0 | **207 s** / 3 / 0 | 368 s / 4 / 0 |
| Dark mode on that site | partly broken | correct | correct, most thorough |
| Edit that site (localStorage + contact form): wall time | - | **337 s** | 377 s |
| Edit quality | - | works; inline styles, no labels | cleaner markup, labels, dark-mode styling |

Integration test (real agent, real server, create then edit `hello.txt`): passes on Qwen3.5-9B in 115 s.

## Findings that shaped the design

* **Cores**: CPUs 0-3 are Cortex-A78C, 4-7 are Cortex-A55. 4 threads pinned to 0-3 beat 8 threads (7B: 5.5 vs 3.7 tok/s).
* **Prompt processing is the bottleneck** (~15-30 tok/s on the CPU). Q4_0 reads prompts faster than Q4_K_M (20 vs 15.5 tok/s,
  7B) but generates slower (3.4 vs 5.5); single runs.
* **Tool calling**: the Qwen2.5-Coder models wrote calls as text in different formats (hence `textcalls.py`);
  Qwen3 / Qwen3.5 return native structured calls with `--jinja`.
* **Intermittent stalls** (a request at 0.4 tok/s, 113 s wall, then 6 s for the same request) were seen with the default
  mmap loading. They fit the model's file-backed pages being evicted from the page cache and re-read from eMMC. This is a
  hypothesis; `-lm none` removes the dependency and is the default. A controlled reproduction was not done.
* **NPU (Hexagon, via Qualcomm GenieX v0.9.3)** works: Qwen2.5-Coder 3B ran at 16-17 tok/s with ~500 tok/s prompt
  processing (CPU: 13 and 45). But model size and context share a small memory-mapping budget: the 3B loads at the
  default context, the Qwen3-4B only at <= 3072, the 7B not at all (even at 512), and a partial offload segfaulted. After
  repeated failed loads through `geniex serve` the board rebooted; the cause was not proven. **The NPU is not used by
  this project.** Optional install (needs `sudo apt install libatomic1 qcom-adreno-cl1 sox`, then the GenieX installer
  with `--prefix .cache/geniex`); `env.sh` already points GenieX's cache into the project.

## Not verified / known limits

* The Mac / SSH-tunnel path (`scripts/mac_connect.sh`) is untested; SSH from the board to itself was not possible.
* Model comparison is two tasks, one run each; differences between Qwen3.5-4B and 9B may be partly noise.
* Generated websites were judged by reading the code, never opened in a browser.
* No shell tool: the agent cannot run tests, linters or a dev server (opt-in flag with per-command confirmation is a
  possible next step).
* Qwen3.5-4B/9B have no KPI rows; the KPI rows are for the Qwen3-4B baseline.
* Context above 32k, and memory with a completely full context, were not measured. The estimate for 64k (~14 GB) says it does not fit.
* The slowdowns' cause (page-cache eviction) is a hypothesis.

## Closing, teardown, disk

Stop the server with Ctrl-C in its terminal (or `pkill -x llama-server`). Free the heavy files with
`./teardown.sh --yes` (removes `.venv models .cache` only; never source, `results/`, `logs/`, `workspace/`, `.env`).
Disk is recorded in `docs/disk-coding-agent-*.txt`: installed ~17.9 GB freed by teardown (venv 0.5 GB, models 12 GB,
`.cache` incl. the llama.cpp build and the optional GenieX install).

### Clean rebuild proof

Done on 2026-11-10: `./teardown.sh --yes` (freed 17.9 GB: free disk 16.5 GB -> 34.4 GB), then `./setup.sh` from that state:
exit 0 in 929 s (venv + pinned requirements, llama.cpp v0.9.0 build, 4 models downloaded and sha256-verified).
Afterwards: `pip freeze` is identical to the committed `requirements.txt`; 80 unit tests pass; the integration test
(real agent, real server on the default Qwen3.5-9B) passes in 151 s. Free disk after setup: 20.8 GB (project ~14 GB installed
right after setup; it grows with the GenieX install and any extra build output). Numbers: `docs/disk-coding-agent-*.txt`.
The llama.cpp configure step prints a harmless warning about downloading the optional web-UI bundle; the UI is disabled
(`--no-webui`) and the server does not need it.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `no llama-server answering` | start `./serve.sh` first; check `LLAMA_PORT` |
| `llama-server not built` | run `./setup.sh` |
| First request very slow | normal: ~1.2k tokens of prompt are read once; later turns are cached. Use `./serve.sh 4b` for speed |
| A request occasionally takes minutes | keep `-lm none` (default); don't run other heavy jobs at the same time |
| `Model loading failed` from a GenieX server | do not retry repeatedly; the NPU path is unsupported here |
| Agent stops with "step limit" / "repeated call" | the model looped; rephrase the request smaller |
| `setup.sh: not enough free disk` | free space or `MIN_FREE_MB=6000 ./setup.sh` (downloads still need ~12 GB) |

## Layout

```
src/agent/         the agent (stdlib only)      server/    build_llama.sh, serve.sh, pinned llama.cpp tag + source sha256
tests/             80 unit + mock-LLM tests, 1 integration test (needs a running server; skips itself otherwise)
scripts/           bench.py (KPI benchmark), run_task.py, task_*.txt, compare_edit.sh, mac_connect.sh
models.txt         name  url (pinned revision)  sha256       requirements.in / .txt   pinned build tools (cmake, ninja, ziglang, psutil)
setup.sh teardown.sh run.sh serve.sh env.sh .env.example     workspace/  logs/   (gitignored)
```

Tests: `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -t .` (the integration test runs only if
`./serve.sh` is up).
