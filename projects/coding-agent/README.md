# coding-agent

A small **terminal coding agent that runs fully offline** on the Arduino VENTUNO Q (Qualcomm Dragonwing IQ8, 8 cores,
16 GB, aarch64 Linux). You type a plain-English request ("create a landing page", "add a dark mode toggle to app.js",
"delete the old backup files"); a local LLM reads, writes, edits and deletes files in one workspace folder, using tool
calls. Everything runs on the **CPU**; no cloud API, no NPU, no MCU, no App Lab.

It is Claude-Code-like in spirit, not in strength: it is a 4-9 billion parameter model on a 4-core CPU. Expect minutes,
not seconds, per multi-file task (see [Measured results](#measured-results)).

## Status and conclusion (2026-11-11)

**Proof of concept: done and torn down.** The environment was removed with `./teardown.sh --yes` on 2026-11-11 to free
the board (13.6 GB); `./setup.sh` rebuilds everything (~15 min plus downloads, proven by a clean rebuild).

What worked:

* A local model on the board's CPU drove real file-editing tool calls reliably: Qwen3.5-9B built a 3-file, responsive,
  red-and-white company landing page (Ecrio test page) **in about 25 minutes**, used from a Mac through `agent-here`,
  with the files written on the Mac. The result looked reasonable for a model this size.
* The safety design held up: confinement, a diff and approval before every change, trash for overwrites and deletes,
  retry and loop limits.
* The Mac workflow became one install line and one command (`agent-here` in any folder), with a terminal UI in the
  style of the Claude Code CLI (Shift+Tab for ask / auto / plan modes, approval menu, progress spinner).

What did not:

* **Speed.** Reading the prompt runs at only ~15-30 tokens/s on the CPU, and an agent re-reads a growing conversation
  plus file contents at every step. Multi-file tasks take 5-25 minutes. That makes a coding agent a poor fit for this
  hardware: usable as a demo, too slow for everyday work.
* **The NPU does not rescue it** (details under [Findings](#findings-that-shaped-the-design)): it reads prompts ~11x
  faster (~500 tokens/s), but only small models load, with a context of ~3k tokens at most, too little for an agent's
  instructions, tool definitions and files. It was also unstable (crashes on partial offload, empty replies, one board
  reboot with unproven cause).

If this hardware is used again for language models, tasks with **short context and one reply** suit it better, and
are where the NPU would pay off: one-shot generation (a function, a commit message from a diff), summarising or
classifying short text (logs, sensor events, tickets), short-turn chat, or describing what a camera sees next to the
vision models of [`object-finder`](../object-finder/README.md). None of these were built or measured.

## Contents

1. [How it works](#how-it-works)
2. [Models used and when](#models-used-and-when)
3. [Setup from a fresh clone](#setup-from-a-fresh-clone)
4. [Run on the board](#run-on-the-board)
5. [Use it from another computer: `agent-here`](#use-it-from-another-computer-mac-or-linux-agent-here)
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
  streaming chat client; `textcalls.py` recovers tool calls a model wrote as plain text; `log.py` the transcript;
  `ui.py` the terminal UI (modes, approval menu, spinner, paste chips); `__main__.py` picks the UI or the plain REPL.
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

In a terminal the agent opens an interactive UI modelled on the Claude Code CLI (`--plain`, or piped input, gives
the old line-by-line REPL):

```
╭──────────────────────────────────────────────────────────╮
│ ✻ Board coding agent  (local model, files stay here)     │
│   model     Qwen3.5-9B-Q4_0.gguf  ·  context 16384 tokens │
│   folder    ~/code/ecrio-poc                              │
╰──────────────────────────────────────────────────────────╯
> Create hi.txt containing exactly: …
╭─ write hi.txt (new file, 20 chars)
│ +hello from the board
╰─
⏺ Write(hi.txt)
  ⎿  created hi.txt (20 chars)
⏺ I created hi.txt containing exactly "hello from the board".
  ✻ 20s · 1 tool call · 57 tokens out
────────────────────────────────────────────────────────────
>
────────────────────────────────────────────────────────────
  ⏵⏵ auto-accept changes (shift+tab to cycle)     context 5% · /help
```

* **Modes, switched with Shift+Tab** at any time (or `/ask`, `/auto`, `/plan`; start with `--auto` or `--plan`):
  **ask** shows the diff of every write/edit/delete and asks; **auto** applies changes without asking;
  **plan** is read-only: the agent may read files but changes are refused, and it answers with a plan.
* **Approval menu**: `1` yes, `2` yes and switch to auto mode, `3` no and type what to do instead (that text goes back
  to the model). `y`/`n`, arrows + Enter and Esc work too.
* **While it works** a spinner shows what it is doing (`Thinking`, `Preparing Write`, `Write index.html`), the elapsed
  time and the tokens streamed so far. Ctrl+C interrupts the request (its work is rolled back from the conversation;
  files already written stay).
* **Input**: pasted multi-line text becomes one `[Pasted text #1 +12 lines]` chip and is sent as one request; `\` then
  Enter adds a line; ↑/↓ history; Esc clears; Ctrl+D or Ctrl+C twice quits. `/help`, `/status` (context use), `/clear`
  (forget the conversation), `/exit`.

The first request of a session is the slowest (the system prompt and tool definitions, ~1.2k tokens, are read once at
~15-30 tokens/s; later turns reuse the prompt cache). Transcripts (prompts, tool calls, results, token counts, timings,
retries, and per prompt tool calls / retries / wall time) go to `logs/session-*.jsonl`, outside the workspace.

## Use it from another computer (Mac or Linux): `agent-here`

The model runs on the board; the agent and your files stay on your computer. Only model requests travel, through SSH,
and the board's server stays bound to its loopback, so nothing is exposed on your network.

**Install, once** (one line on the Mac; needs `python3`, which macOS offers to install via `xcode-select --install`):

```bash
ssh arduino@<board-address> CV-Project/ventuno-q-lab/projects/coding-agent/scripts/installer.sh | bash
```

The board prints an install script (`scripts/installer.sh`) that carries the agent source and the launcher, and
remembers the address you used plus `<hostname>.local` as a fallback. It installs `~/.local/bin/agent-here` and
`~/.local/share/board-agent/` (source, config, transcripts in `logs/`), and adds `~/.local/bin` to `PATH` in
`~/.zshrc` (or `~/.bashrc`) if needed: open a new terminal afterwards. Nothing is installed on the board.

**Use**:

```bash
cd ~/code/my-project && agent-here         # this folder is the workspace
agent-here --auto                          # start in auto mode (any agent flag passes through)
agent-here --start 4b                      # if the server is down, start the fast model instead of the 9B
agent-here --status | --stop-server | --update
```

`agent-here` tries the saved addresses, opens **one** SSH connection (so a password is asked at most once; with
`ssh-copy-id arduino@<board-address>` never), checks the model server and offers to start it if it is not running
(`./serve.sh` on the board, waiting while the model loads), forwards a free local port (18080-18099) through that same
connection, runs the agent on the current folder, and closes the connection when you quit. The model server keeps
running for the next session. It refuses to run in `/` or your home folder (too much for an agent to be able to change).
`--update` (or re-running the install line) copies the board's current source again. Edit
`~/.local/share/board-agent/config` if the board's address changes, or pass `--board <address>`.

With VS Code Remote-SSH you can also just run `./run.sh` in the board's integrated terminal and watch the files
appear in the Explorer.

## Safety and robustness

* **Workspace confinement**: every path is resolved with `realpath` inside the workspace. `../` escapes, absolute paths
  outside, sibling-prefix tricks (`/ws-evil`) and symlinks pointing out are rejected (tests for each).
* **Confirmation**: in ask mode write/edit/delete show a short diff or summary and ask; read-only tools never ask; auto
  mode skips the question; plan mode refuses every change.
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

* `agent-here` and the UI were used by the user on a Mac (real `ssh`) to build the Ecrio test page: install line,
  connection, approvals and the finished site worked. On the board they were also tested with a stand-in for `ssh`
  (host fallback, `--status`, home-folder refusal, port forwarding, closing the connection) and in a pseudo-terminal.
  Not specifically checked: the path where `agent-here` starts a stopped server, and every key in every Mac terminal.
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
Disk is recorded in `docs/disk-coding-agent-*.txt`. Final teardown on 2026-11-11 (`docs/disk-coding-agent-wrapup.txt`):
venv 0.5 GB + models 12 GB + `.cache` 1.5 GB (llama.cpp source and build, pip and zig caches) = **13.6 GB freed**, free disk
20 GB -> 33 GB. Session transcripts (`logs/`) and the GenieX leftovers were deleted at the same time. Not undone: the apt
packages installed for the NPU test (`libatomic1 qcom-adreno-cl1 sox`; remove with `sudo apt remove` if unwanted).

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
| `agent-here: cannot reach the board` | board off or on another network; `agent-here --board <address>` or fix `~/.local/share/board-agent/config` |
| `agent-here: command not found` after install | open a new terminal (PATH was added to `~/.zshrc`), or run `~/.local/bin/agent-here` |
| Shift+Tab does nothing / odd characters in the input | the terminal sends other key codes: use `/ask` `/auto` `/plan`, or `--plain` for the line REPL |

## Layout

```
src/agent/         the agent (stdlib only)      server/    build_llama.sh, serve.sh, pinned llama.cpp tag + source sha256
tests/             97 unit + mock-LLM tests, 1 integration test (needs a running server; skips itself otherwise)
scripts/           bench.py (KPI benchmark), run_task.py, task_*.txt, compare_edit.sh,
                   installer.sh + agent-here (use from another computer)
models.txt         name  url (pinned revision)  sha256       requirements.in / .txt   pinned build tools (cmake, ninja, ziglang, psutil)
setup.sh teardown.sh run.sh serve.sh env.sh .env.example     workspace/  logs/   (gitignored)
```

Tests: `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -t .` (the integration test runs only if
`./serve.sh` is up).
