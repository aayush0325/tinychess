# TinyChess

**[Play TinyChess](https://tinychess-1m.vercel.app/)** ·
**[Research paper](https://tinychess-1m.vercel.app/report.pdf)** ·
**[Models on Hugging Face](https://huggingface.co/aayush0325/tinychess-1m)** ·
**[576 recorded games](results/arena/)**

**Can a million-parameter transformer learn which squares are under attack?**
I trained two policies on the same 40 million Lichess positions, one with attack
maps and one without. Both predicted about 53% of held-out human moves.
Even without attack features, a linear probe recovered opponent attacks
from layer four with **0.998 AUROC**.

I then fine-tuned the attack-feature model with reinforcement learning and
played all three against Stockfish. RL had the highest estimated performance
rating, but the comparison couldn't establish a gain.

[![TinyChess inspecting a real position from a win against Stockfish, with candidate moves and attention from h4.](report/demo.png)](https://tinychess-1m.vercel.app/?study=mate)

## Try the model

[Open the live board](https://tinychess-1m.vercel.app/) or extract the
[offline ZIP](https://github.com/aayush0325/tinychess/releases/latest/download/TinyChess-demo.zip)
and open `index.html`. The [WebAssembly SIMD runtime](web/runtime.c) runs locally
in your browser. No Python, API key, GPU or chess engine is needed to play.

1. **Play.** Select a piece and its destination. The network replies with its
   highest-probability legal move. Start a new game to play Black.
2. **Intervene.** [Study a mate against Stockfish](https://tinychess-1m.vercel.app/?study=mate).
   Inspect `h4` at layer 6. The model gives more attention to `h7` than `h8`,
   but plays `Qh8#`. Select a single head, then *Mute this head*. This zeroes
   its contribution and reruns the network. Attention alone isn't a causal explanation.
3. **Find a regression.** [Study the missed mate after RL](https://tinychess-1m.vercel.app/?study=miss).
   Switch between the attack-feature and RL checkpoints. The supervised policy
   prefers `Qa8#`; fine-tuning moves `Qxf5` into first place. You can also load a
   FEN, replay any recorded game, or branch from a previous position.

## Architecture

All three checkpoints have 1,062,595 parameters, six layers, four heads per layer,
128 hidden dimensions, 2D rotary attention and learned square embeddings. The
network scores moves and predicts win/draw/loss directly from the current position.
Chess rules filter illegal actions. No board expansion, search or engine scoring
is used to choose a model move.

![The square encoder and six transformer blocks feed a move pointer and an independent outcome head.](report/architecture.png)

The same game illustrates why attention alone can be misleading. The queen's
final attention row favors h7, although the policy chooses h8. The demo lets
you compare the prediction before and after removing an attention head.

![The attention row for h4 at three depths in game 133.](report/attention.png)

## Results

| Checkpoint | Human top 1 | Top 3 | Novel top 1 | W–D–L vs. Stockfish | Performance Elo (95%) |
|---|---:|---:|---:|---:|---:|
| [Pieces only](models/pieces/) | 52.85% | 81.18% | 52.74% | 110–29–53 | 1,758 (1,706–1,812) |
| [Attack features](models/attacks/) | 52.89% | 81.24% | 52.84% | 114–19–59 | 1,753 (1,693–1,815) |
| [After RL](models/rl/) | 52.55% | 80.96% | 52.49% | 109–39–44 | 1,781 (1,717–1,845) |

The test split has 50,000 positions from held-out games. Uniform legal moves
get 6.05% expected accuracy. The novel subset excludes canonical boards found
in the training pool, leaving 39,915 rows.

![Matched training curves on the same validation set.](report/learning.png)

### What did the transformer learn?

The untrained control reached 0.824 AUROC at layer four. Muting the first head of
the first layer in the trained pieces-only model increased move log loss by
0.726 nats, the largest of 24 interventions. Removing all attack flags at inference
from the model trained with them cut novel-board top 1 to 25.5%.
[Probe and ablation data](results/study.json)

![Opponent attack probes across layers, with a random initialization control.](report/probes.png)

### What changed after RL?

The attack-feature checkpoint had the lowest validation move NLL. Starting from
that model, the one-step bandit used 393,216 on-policy samples across 98,304
training positions, leave-one-out advantages and a KL anchor. Stockfish 14.1
provided the rewards. In a separate 1,024-position audit, RL changed 97 moves:
44 improved the measured reward, 52 worsened it and one tied.
[Engine audit](results/audit.json)

![Rating estimates with 95% intervals from resampling openings.](report/strength.png)

Each policy played both colors of 32 openings at UCI_Elo 1320, 1600 and 1900.
Stockfish 17.1 used one thread, 16 MiB hash and 10,000 nodes per move. We fit
the Elo expected-score curve to those settings and resampled whole openings
10,000 times. **The estimates are relative to this setup, not human ratings.**
The paired RL difference was +28 Elo (95% interval: −65 to +118). Against the
1900 setting, RL won four fewer games than its parent but drew 25 instead of six.
Fourteen were threefold repetitions.
[Scoring code](tinychess/arena.py) · [Paired analysis](results/arena/paired.json)

### Cost and speed

The two H100 runs took about 11½ minutes each in parallel. RL took 142 seconds
on an L4 with CPU engine workers. [Metered Modal usage](results/modal-costs.json)
was **$1.92**. On a Ryzen 7 7435HS laptop, single-threaded CPU prediction took
a median **5.2–5.3 ms** including legal move selection.
[Latency and mate test](results/benchmark.json)

## Run locally

Python 3.12 was used for the local experiments. With `uv` on Linux:

```bash
git clone https://github.com/aayush0325/tinychess.git
cd tinychess
uv venv --python 3.12
source .venv/bin/activate
uv pip install 'torch==2.9.1+cpu' --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
python -m tinychess.play --checkpoint models/pieces/policy.pt --human white
python -m tinychess.play --checkpoint models/rl/policy.pt --fen '2r2Bk1/1pqbpp2/p2p2p1/8/3nP1PQ/2P5/P1P5/1K1R1B1R w - - 1 21'
```

The original PyTorch checkpoints are included. For the standalone SafeTensors
release, see [the model card](https://huggingface.co/aayush0325/tinychess-1m).
The same loader supports both formats:

```bash
hf download aayush0325/tinychess-1m model.safetensors --local-dir dist/attacks
python -m tinychess.play --checkpoint dist/attacks/model.safetensors --human black
```

For engine matches, install [Stockfish](https://stockfishchess.org/download/).
The harness checks `STOCKFISH`, `PATH`, `/usr/games/stockfish` and the local
`.tools/usr/games/stockfish` in that order. An explicit `--engine` takes priority.

```bash
python -m tinychess.arena --checkpoint models/rl/policy.pt \
  --pairs 4 --levels 1320 1600 1900 --nodes 10000 --workers 2 --out results/quick
```

The full run used `--pairs 32 --workers 6` for each of `pieces`, `attacks`, `rl`.
Each output directory contains PGN and JSON. Reruns can differ because weakened
Stockfish randomizes play. `python -m tinychess.compare` recomputes the paired
differences from `results/arena/`. `python -m tinychess.benchmark` runs the
timing, mate and engine audits using the test shard (see below).

## Reproduce training on Modal

Source: [Chessnet Lichess 2000+ positions](https://huggingface.co/datasets/nikaata007/chessnet-lichess-2000plus),
CC0, revision `ecba752c60e34f2d76ce1022d4f82641ecd26390`. Data from the
[Lichess open database](https://database.lichess.org/), October 2026. The dataset
uses player ratings ≥2000, base time ≥180 seconds and game-disjoint splits.
The experiment uses training shards 0–39 and the first 50,000 validation/test
rows each. Source SHA-256s are checked before packing. The native packer verifies
each target against the legal list. Its 128-action storage bound is checked and
does not restrict inference.

```bash
uv pip install -r requirements-dev.txt
modal setup  # only if the workspace is not configured
modal run modal_prep.py::stage --shards 40
modal run modal_train.py --shards 40 --steps 40000
modal run modal_rl.py::run --steps 512
modal run modal_study.py::run
```

These are finite jobs. No server or persistent GPU is deployed. The scripts cap
concurrency, hardware, steps and timeouts and set retries to zero. Each invocation
incurs its own usage. Use `modal billing report --for today --json` for the
workspace's actual usage. The prepared volume is about 20 GB. Download into
a fresh folder so the published experiment stays reproducible:

```bash
mkdir -p rerun
for tag in pieces attacks rl; do
  mkdir -p "rerun/models/$tag"
  for file in policy.pt history.json; do
    modal volume get tinychess-rope-run1 "models/$tag/$file" "rerun/models/$tag/$file"
  done
done
modal volume get tinychess-rope-run1 study.json rerun/study.json
modal volume delete tinychess-rope-run1
```

The saved `.pt` files contain the architecture, weights and run metadata for
inference or fine-tuning, not optimizer state for exact mid-run resumption.
`python -m tinychess.data --shards 1` optionally prepares a small local data
sample plus the evaluation shards using `g++` and OpenMP. It does not train.

## Rebuild and verify

The demo and report are already built. The following commands regenerate them
from the shipped weights and experiment files. `export_web.py` needs a Clang
build with the wasm32 target and `wasm-ld`. The browser tests run fully offline
after Playwright installs Chromium.

```bash
uv pip install -r requirements-dev.txt
python -m playwright install chromium --only-shell
npm ci --prefix web
npm run vendor --prefix web
python export_web.py
python -m pytest -q
python build_report.py
python export_hub.py
```

`tests/test_web.py` compares WASM against PyTorch on all three checkpoints,
including castling, en passant, underpromotions and Black-to-move orientation.
The seven-page report combines generated figures and tables with a written
interpretation of this run. Update the prose and illustrative games for a new
experiment. The Hub exporter verifies exact parameter equality for each variant
and writes the release and SHA-256 manifest to `dist/hub/`.

For static hosting, serve `web/` without `node_modules/`. The root `vercel.json`
uses the prebuilt assets. The query strings `?study=mate` and `?study=miss`
open the two positions discussed in the paper.

## Code map

| Path | Responsibility |
|---|---|
| [`tinychess/encoding.py`](tinychess/encoding.py), [`pack.cpp`](tinychess/pack.cpp) | Mover-relative tokens, Chessnet conversion, native attack and legal-move generation |
| [`model.py`](tinychess/model.py), [`learn.py`](tinychess/learn.py) | 2D RoPE, pointer policy, outcome head, bfloat16 and CUDA graphs |
| [`rl.py`](tinychess/rl.py) | Sampled actions, parallel engine rewards and policy gradients |
| [`study.py`](tinychess/study.py) | Board-overlap filtering, ridge probes, head knockout and input ablations |
| [`arena.py`](tinychess/arena.py), [`compare.py`](tinychess/compare.py) | Engine matches, PGNs, Elo fits and paired bootstrap |
| [`web/`](web/) | Offline play, game review, attention and live head intervention |

Inspired by Ruoss et al., [*Amortized Planning with Large-Scale Transformers:
A Case Study on Chess*](https://arxiv.org/abs/2402.04494). This project uses
human behavioral cloning followed by a one-step RL experiment, rather than
replicating their large-scale action-value distillation. See [credits](web/CREDITS.md).
