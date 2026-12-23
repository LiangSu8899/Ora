# FlashRT

A third engine for the streaming server, beside SGLang and TensorRT-LLM: Ora as a native program of
[FlashRT](https://github.com/flashrt-project/FlashRT). The vision tower, the hybrid decoder, the action sampler, the
FSQ decoder and the DFlash 2 drafter are hand-written CUDA kernels for the card, replayed as CUDA graphs; the server
in front is `ora.inference.streaming`, unchanged, so stations, the playground and the suite client talk to it as to
the other engines. It reads the pinned FP8 and NVFP4 exports as they are: no engine build, no export, no calibration
step.

On the same card with the same checkpoints an action request takes 47 to 59 ms where TensorRT-LLM takes 88 to
105 ms, one model serves several robots, and A100 / A800 and Jetson AGX Thor are served as well
([Measurements](#measurements)).

## Quick start

```bash
# once per node (needs nvcc of a CUDA 13 toolkit): the card's checkpoints, the environment, the kernel library
scripts/playground_setup.sh --flashrt

# the playground: one FlashRT server on GPU 0 for two sim stations
scripts/playground.sh --engine flashrt --gpus 0 --stations 2 --station-gpus 0

# or the model server alone (its setup: scripts/playground_setup.sh --server-only --flashrt)
serving/flashrt/run.sh --gpu 0                # one robot, ws://127.0.0.1:18371
serving/flashrt/run.sh --gpu 0 --robots 3     # three robots on the card
```

What is where:

| | |
|---|---|
| `serving/flashrt/serve.py` | the server entry of this repository: reads the preset, picks the checkpoints the card is served with, starts the engine's server. No engine code |
| `serving/flashrt/run.sh` | runs it in the engine's environment |
| `envs/flashrt/` | the environment (`pyproject.toml`, `uv.lock`), the two commits to check out (`sources.env`) and `install.sh`, which checks them out and compiles the kernel library |
| [FlashRT-Nexus](https://github.com/LiangSu8899/FlashRT-Nexus) `examples/ora_robot` | the backend behind the streaming server: it implements this repository's `StreamingBackend` (sessions, the several-robot scheduler, the table of cards) |
| [FlashRT](https://github.com/flashrt-project/FlashRT) | the program and its kernels |

A new card or a faster kernel arrives by moving a commit in `envs/flashrt/sources.env`.

## Cards and checkpoints

| GPU | Architecture | Checkpoints (`--precision`) | Kernel library |
|---|---|---|---|
| RTX 5090 and the RTX 50 series, RTX PRO 6000 Blackwell | SM 12.0 | `mixed`: `policy-nvfp4` + `dflash2-nvfp4` | `sm120` |
| Jetson AGX Thor | SM 11.0 | `mixed`: `policy-nvfp4` + `dflash2-nvfp4` | `sm110` |
| H100, H200 | SM 9.0 | `fp8` (default): `policy-fp8` + `dflash2-fp8`; `mixed` | `sm90` |
| A100, A800 | SM 8.0 | `mixed`: `policy-nvfp4` + `dflash2-nvfp4` | `sm80` |

The table is FlashRT-Nexus's `examples/ora_robot/targets.py`; the launcher picks the row of the GPU it is given and
refuses a card or a checkpoint pair outside it. The BF16 checkpoint is not served by this engine.

## Set up a node

The node needs the NVIDIA driver, `git`, `g++` and a **CUDA 13 toolkit** (`nvcc`): FlashRT's kernel library is
compiled on the node for its GPU, in about a minute (about two on a Jetson AGX Thor).

```bash
scripts/playground_setup.sh --flashrt                # model server, sim stations and UI
scripts/playground_setup.sh --server-only --flashrt  # the model server alone
```

This installs, each step idempotent:

1. each distinct default policy and drafter pair for the supported GPUs into `.cache/models`. An H100 / H200 uses
   FP8 and the other cards use NVFP4. A node with both an H100 and an A100 gets both pairs, even if you plan to
   launch only one GPU. Use `--precision fp8` or `--precision mixed` to install just one pair;
2. the lockfile of `envs/flashrt` into `envs/flashrt/.venv` (PyTorch with the CUDA 13 runtime and what the `ora`
   package imports; no TensorRT-LLM, no SGLang; x86-64 and, for Thor, aarch64);
3. `envs/flashrt/install.sh`: FlashRT and FlashRT-Nexus at the commits of `sources.env` into `.cache/flashrt`, and
   `libflashrt_hybrid_<library>.so` for every supported GPU architecture of the node (on Thor also the CUTLASS
   headers that library is written on).

`nvcc` is taken from `NVCC`, `PATH`, `$CUDA_HOME/bin` or `/usr/local/cuda/bin`.

On a fresh cloud node the whole setup (checkpoints, environments, library) took 145 s on an H200 and 164 s on an
A100. On a Jetson AGX Thor the environment took 77 s and the library 1 min 49 s, with the board's CUDA 13.2
toolkit. Chats with a video need a complete FFmpeg on the node, as with the other engines (the setup installs the
`ffmpeg` package when the command is missing).

## Run

The playground with this engine, like the others:

```bash
scripts/playground.sh --engine flashrt --gpus 0 --stations 2 --station-gpus 0
scripts/playground.sh --setup --engine flashrt --gpus 0 --stations 2 --station-gpus 0   # a fresh node: setup first
```

One FlashRT server per model GPU (tmux session `<prefix>-flashrt-<i>`), the stations spread over them
(`--flashrt-robots N`: episodes per server), the preset's cameras, decode and serving context. `--precision`,
`--checkpoint` and `--drafter` go to the server when given; everything after `--` goes to FlashRT-Nexus `serve.py`.

A headless trial, as in [the evaluation guide](../../docs/workflows/evaluations.md#headless-abc-simulation) with this
engine:

```bash
export ABC_MJB_CACHE="$PWD/.cache/abc-scenes"
scripts/playground_setup.sh --flashrt
PYTHONPATH="$PWD" envs/abc-sim/.venv/bin/python -c \
  'from ora.playground.stations.backgrounds import catalog, ensure_package; catalog(ensure_package())'
scripts/playground.sh --prefix abc --engine flashrt --no-view --no-prewarm \
  --gpus 0 --station-gpus 0 --stations 1 --station-port 8800 --port 8780
PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor" envs/abc-sim/.venv/bin/python \
  -m ora.playground.suite outputs/abc/flashrt --model 18371 --stations 8800 \
  --tasks '^put_plastic_bottles_in_bin$' --seeds 0
```

The model server alone:

```bash
serving/flashrt/run.sh --gpu 0                       # the card's default checkpoints, preset real
serving/flashrt/run.sh --gpu 0 --preset abc-sim      # the simulator's cameras and decode
serving/flashrt/run.sh --gpu 0 --precision mixed     # on an H100 / H200: the NVFP4 pair instead of FP8
```

It listens on `127.0.0.1:18371` and prints `ORA_NATIVE_READY` when the kernels are loaded, the CUDA graphs captured
and the startup turns run: 13 s after the launch on an RTX 5090, 46 s on a Jetson AGX Thor
([Memory and startup](#memory-and-startup)). The socket opens just after this log line. The playground waits for
the listener and checks its address. Standalone clients can poll `http://127.0.0.1:18371/health` for HTTP 200.
The bind address stays on loopback even when forwarding engine options. To attach stations and the UI:

```bash
scripts/playground.sh --model ws://127.0.0.1:18371 --preset abc-sim --stations 1 --station-gpus 0
```

From another node, forward the port over SSH and give the forwarded address to `--model`.

| Option | Default | Meaning |
|---|---|---|
| `--gpu N` | 0 | the GPU; its architecture selects the program and the library |
| `--precision fp8\|mixed` | the card's | which pinned pair of `.cache/models` to serve |
| `--checkpoint DIR`, `--drafter DIR\|none` | from `--precision` | other directories of the same formats; `none`: the policy alone |
| `--preset real\|abc-sim` | `real` | the cameras and the decode options (text and action temperature / top-k) of `ora/playground/presets.py` |
| `--cameras HxW,HxW,HxW` | the preset's | top, left wrist, right wrist |
| `--context N` | the preset's (131072) | tokens an episode may keep: every reasoning turn stays for the episode (its frames, about 930 tokens with the `abc-sim` cameras and 1080 with the `real` ones, and its text), action turns do not. Sets the memory per robot ([Memory and startup](#memory-and-startup)) |
| `--robots N` | 1 | robots that share this model (below) |
| `--port N` | 18371 | loopback only |
| `--print` | | show the engine's arguments, do not start it |
| `-- ...` | | to FlashRT-Nexus `examples/ora_robot/serve.py`: `--no-speculate`, `--serial-jpeg`, `--latency-trace FILE`, `--budget-ms`, ... |

Env: `FLASHRT_PYTHON` (`envs/flashrt/.venv/bin/python`), `FLASHRT_SOURCES` (`.cache/flashrt`), `MODELS_DIR`
(`.cache/models`). FlashRT ignores the other engines' BF16 settings (`CHECKPOINT`, `DRAFTER`, `CHECKPOINT_URI`,
`DRAFTER_URI`) and unsuffixed `policy` / `dflash2` caches. Use `--checkpoint` and `--drafter` for local quantized
weights. Each explicit path skips its corresponding download with `playground.sh --setup`. The mixed install also
accepts `MIXED_CHECKPOINT_URI` for the NVFP4 policy. FlashRT's own switches are environment variables, e.g. the
prefill arithmetic on SM 9.0 / SM 8.0 (`FRT_SM90_LONG=fp8|s8|bf16`, `FRT_SM80_LONG=s8|bf16`; its
`docs/ora_rtx_sm90.md`, `docs/ora_rtx_sm80.md`, and `docs/ora_thor_sm110.md` for Thor).

### Several robots on one GPU

`--robots N` keeps one model on the card and gives up to N robots an episode each. Their turns are scheduled stage by
stage (observation, action tokens, reasoning rounds) by earliest deadline, and action turns that wait together share
their weight passes, with each robot's results exactly those it would get alone.

```bash
serving/flashrt/run.sh --gpu 0 --robots 3
```

Two things bound N. Memory: each robot has its own context ([Memory and startup](#memory-and-startup)); a 32 GB
card holds two robots at the default `--context 131072` and four at `--context 32768`. Time: the robots share
the card, so the request time grows with the robots that ask at once
([Several robots on one card](#several-robots-on-one-card): three on an H200 and two on an RTX 5090 stay on the
reference station's clock). The server serves the robots it is given; how many a card carries on time for a given
clock, and which card a robot goes to when there are several, is computed by FlashRT-Nexus's admission from the
stage times the card measured (`examples/ora_robot/cards.py` and `docs/fleet_admission.md` there).

## The protocol it serves

The server in front is this repository's, so the wire protocol is the same, and the backend behind it serves what
the TensorRT-LLM and SGLang backends serve (the hello message's capability flags say the same):

| Part of the protocol | FlashRT backend |
|---|---|
| Observations, routes, reasoning text, action chunks, task done, debug fields | served |
| Decode options per observation (`temperature` / `top_k`, `text_*`, `action_*`) | served, resolved as the other engines do. An action top-k other than the preset's is that turn's own (its action slots run outside the captured graph) |
| Reasoning text at a temperature (`real`: 0.1, top-k 10) | served: speculative sampling against the DFlash 2 drafts, the rule of `greedy_draft_accept`; top-k 1 to 64 |
| Proprioception options (state left out, training noise) | served |
| Operator chat on an observation (`user_chat`; the suite's task-prompt relays), replies without reasoning | served: the first message on the frame, follow-ups as text alone, as the other engines |
| Chat with an uploaded image or video, chat without an observation, video sampling controls, the video estimate | served. The turn is lowered by this repository's own code (`prepare_media_chat`, as the SGLang server calls it): video sampling within the context, tokens, positions, which video patches leave attention |
| Externally authored plans (`assistant_prefill`) | served |
| Episodes that declare their own cameras | served within `--max-image-tokens` (4096), on a general vision path that is slower than the server's own cameras |
| Action-turn overrides (`minimum_action_turns`) | not served, as by the other engines |

FlashRT-Nexus has a client that walks a running server through every row above and prints what each turn returned
(23 steps, `PROBE OK` at the end):

```bash
PYTHONPATH="$PWD" envs/flashrt/.venv/bin/python .cache/flashrt/FlashRT-Nexus/examples/ora_robot/protocol_probe.py \
  --url ws://127.0.0.1:18371
```

## What it does differently

* **The frame sent again after a reasoning turn or a chat reply.** The client sends the same frame again for the
  action. The turn of that frame is computed ahead, under a capsule of the episode state; if the observation that
  arrives is byte-equal (frames, state, decode options) the computed turn is the answer, otherwise the capsule is
  restored and the turn runs. `--no-speculate` turns it off.
* **JPEG decoding.** The cameras of an observation are decoded on a thread each: the same decoder, the same checks,
  the streaming server's parser unchanged. `--serial-jpeg` decodes them one after another, as the other engines do.
* **The server's cameras are its fast path.** The vision tower, the buffers of a turn and the CUDA graphs are built
  for the cameras the server starts with (`--preset` / `--cameras`): 1024 rows a turn for the three 450 x 600
  cameras of `abc-sim`, 1216 for the `real` preset's. A turn with more rows (a long task prompt or chat message,
  uploaded media) is appended in chunks; an episode with other cameras runs on the general vision path.
* **One architecture per process**, and the context (`--context`) is fixed when the server starts: its buffers are
  allocated per robot at start, nothing grows afterwards ([Memory and startup](#memory-and-startup)). An episode
  that outgrows the context ends with `token_limit`, as with the other engines.
* **Media turns need FFmpeg and the checkpoint's processor**, as with the other engines: the setup installs FFmpeg
  when it is missing; the processor is loaded while the server starts.

## Measurements

Measured with this repository's own tools: the reference station and the suite client (`ora/playground`), three
450 x 600 cameras (the `abc-sim` preset), the pinned checkpoints, and the official server on the same machine.
A *request* is the client's time from sending an observation to receiving the answer: an *action request* is
answered with an action chunk, a *request with reasoning* with reasoning text.

### One robot, closed loop

FlashRT against TensorRT-LLM on the same card with the same checkpoints, same tasks and seeds.

| Card | Checkpoints | Action request p50 / p95, FlashRT | TensorRT-LLM | With reasoning p50, FlashRT | TensorRT-LLM | Task success, FlashRT | TensorRT-LLM |
|---|---|---|---|---|---|---|---|
| RTX 5090 | NVFP4 pair | **51.2 / 54.6 ms** | 95.1 / 100.6 ms | **132.0 ms** | 250.2 ms | 11 / 15 | 9 / 15 |
| RTX PRO 6000 Blackwell | NVFP4 pair | **54.7 / 57.4 ms** | 88.0 / 92.4 ms | **145.2 ms** | 241.5 ms | 22 / 30 | 22 / 30 |
| H100 | FP8 pair | **58.5 / 65.3 ms** | 104.9 / 109.5 ms | **148.3 ms** | 253.1 ms | 11 / 15 | 11 / 15 |
| H200 | FP8 pair | **47.2 / 49.7 ms** | 92.4 / 94.6 ms | **124.2 ms** | 219.5 ms | 12 / 15 | 12 / 15 |
| Jetson AGX Thor | NVFP4 pair | **164 / 174 ms** | 420 / 423 ms | | | 11 / 16 | 10 / 16 |
| A100 80 GB, A800 | NVFP4 pair | **96 - 97 ms** | does not run | | | | |

How each row was taken:

* **RTX 5090, H100**: 3 tasks (count one into opaque box, in-hand transfer, turn mug right side up) x seeds 0 - 4,
  the station in real time with GPU rendering.
* **RTX PRO 6000 (seeds 0 - 9), H200 (seeds 0 - 4)**: the same 3 tasks on cloud containers without GPU graphics,
  where the station renders on the CPU in lockstep: the latencies are the model's, the success rates are not
  comparable with the real-time rows.
* **Jetson AGX Thor**: latency on real-time 60-chunk runs of one task; success on the six tasks whose simulator
  assets were on the board (16 episodes), in lockstep. TensorRT-LLM there is the server with its SM110 patches.
  Neither server keeps the station's 166.7 ms chunk clock on the board, so a Thor serves one robot on a slower clock.
* **A100 80 GB, A800**: one virtual robot on the station's clock (below); the other engines do not run on SM 8.0.
* Actions are sampled, so single episodes flip between runs; the per-task counts are in FlashRT-Nexus's
  `examples/ora_robot/README.md`.

To repeat a row: the headless trial of [Run](#run) with the row's tasks and seeds, once with `--engine flashrt` and
once with `--engine trt` (its setup: `--trt`); the request times are in the suite's reports.

### Several robots on one card

Virtual robots on the reference station's clock (a chunk every 166.7 ms, its answer due 101.3 ms after the
request), 100 chunks each: request p50 and the share of chunks that arrived in time.

| Robots | H100, FP8: FlashRT `--robots 4` | TensorRT-LLM, a process per robot | SGLang, one engine |
|---|---|---|---|
| 1 | **59 ms, 99 %** | 107 ms, 1 - 2 % | 121 - 124 ms, 1 - 2 % |
| 2 | **60 - 64 ms, 99 %** | 215 - 218 ms, 1 % | 175 - 177 ms, 1 % |
| 3 | 63 - 95 ms, 71 - 99 % | no third process (31.5 GB each) | 222 - 226 ms, 0.5 % |

| Robots | H200, FP8: FlashRT `--robots 4` | TensorRT-LLM, a process per robot | SGLang, one engine |
|---|---|---|---|
| 1 | **47 ms, 99 %** | 94 ms, 99 - 100 % | 89 - 90 ms, 99 % |
| 2 | **47 ms, 99 %** | 173 - 196 ms, 6 % | 118 - 123 ms, 7 - 22 % |
| 3 | **62 - 74 ms, 99 %** | 279 - 293 ms, 3 % | 157 - 161 ms, 4 % |

On an RTX 5090 with the `real` preset's cameras, two robots are served at 58.6 ms (p95 61.4 ms) with 99.5 % of
their chunks in time; three (at `--context 32768`) at 86.2 ms (p95 109.0 ms) with 87 % in time, so that card keeps
two robots on this clock. On an A100 80 GB and an A800 one robot is served in time at 96 - 97 ms.

The virtual robots are FlashRT-Nexus's client of the streaming protocol (the same client measured the three
engines above):

```bash
PYTHONPATH="$PWD" envs/flashrt/.venv/bin/python .cache/flashrt/FlashRT-Nexus/examples/ora_robot/robots.py \
  --url ws://127.0.0.1:18371 --clients 3 --chunks 100 --out outputs/robots
```

### Memory and startup

Memory allocated when the server is ready (the device reports about 1.7 GiB more), and the time from the launch of
`run.sh` to `ORA_NATIVE_READY` with the checkpoints in the page cache:

| Card | `--context` | 1 robot | 2 robots | 4 robots | Ready after |
|---|---|---|---|---|---|
| RTX 5090, 32 GB (`real` preset) | 131072 (default) | 19.5 GiB | 27.6 GiB | does not fit (nor do 3) | 13 s |
| | 32768 | 15.4 GiB | 17.5 GiB | 19.6 GiB | 13 s |
| | 16384 | 14.8 GiB | | 17.0 GiB | 13 s |
| Jetson AGX Thor, 122 GiB unified (`abc-sim` preset) | 131072 | 17.8 GiB | | | 46 s |

From two robots on, each robot adds about 4.1 GiB at 131072 tokens, 1.1 GiB at 32768 and 0.6 GiB at 16384. An
H200 with two robots at 131072 used 32.5 GB. The context to choose is the longest episode: 131072 is what the other
engines serve; 16384 holds about a dozen reasoning turns, and on Thor at 16384 the failed episodes of two of the
six tasks ended with `token_limit`, on both engines.

### The step alone

In process, without the server (observation to action chunk, medians of 30): 47 ms on an RTX 5090, 46 ms on an H100
with the FP8 pair, 43 ms on an H200, 97 ms on an A100 80 GB and on an A800. Kernel-level numbers, numerics and the
teacher-forced checks against exact arithmetic are in FlashRT's `docs/ora_rtx_sm120.md`, `docs/ora_rtx_sm90.md`,
`docs/ora_rtx_sm80.md` and `docs/ora_thor_sm110.md`.

## Tests

`ora/tests/scripts/test_serve_flashrt.py` (CPU, no checkout needed) covers this repository's side: what `serve.py`
asks of the engine for each preset, the checkpoints it picks, what it refuses.

The engine's tests are where its code is. With the checkouts of the setup:

```bash
cd .cache/flashrt/FlashRT-Nexus && python -m pytest -q tests/test_ora_robot_session.py tests/test_ora_robot_fleet.py
```

runs the backend, the fleet and the choice of program per card against a stand-in model (no GPU, no checkpoint).
FlashRT's kernel, model and session tests need the card and the checkpoints
(`.cache/flashrt/FlashRT/tests/test_ora_rtx_*`, see its docs).

## Moving to another FlashRT commit

Change `FLASHRT_REV` (or `FLASHRT_NEXUS_REV`) in `envs/flashrt/sources.env` and run the setup again: the checkout
moves and the library is rebuilt. `serve.py` uses two files of the checkout: the table of cards
(`examples/ora_robot/targets.py`) and the server entry it runs (`examples/ora_robot/serve.py`).

## Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `nvcc not found` | no CUDA toolkit on the node | install the CUDA 13 toolkit, or set `NVCC` / `CUDA_HOME` |
| `... is CUDA 12` | the toolkit is older than the environment's runtime | use a CUDA 13 toolkit |
| `no FlashRT Ora program for SM x.y` | the GPU is not in the table above | serve it with another engine |
| `this GPU is served with --precision ...` | that checkpoint pair is not served on this card | use the pair named in the message |
| `libflashrt_hybrid_<library>.so is not built` | the setup ran on a node with another GPU | run the setup on this node |
| `CUTLASS not found` | the Thor library's headers were not fetched | run the setup with network access, or set `CUTLASS_DIR` |
| `token_limit: context full` | an episode kept more rows than `--context` | start the server with a larger `--context` |
