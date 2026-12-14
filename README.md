# TinyChess

**[Play TinyChess](https://tinychess-1m.vercel.app/)** ·
**[Guided tour](https://tinychess-1m.vercel.app/?tour=1)** ·
**[Study](https://tinychess-1m.vercel.app/study.html)** ·
**[PDF](https://tinychess-1m.vercel.app/report.pdf)** ·
**[Models on Hugging Face](https://huggingface.co/aayush0325/tinychess-1m)** ·
**[Tournament](results/arena/)** · **[Confirmation](results/confirmation/)**

**How strong can a tiny chess transformer become without searching future boards?**
I trained two model sizes on up to 77 million Lichess positions, with and without
explicit attack features. Then I compared human imitation, Stockfish distillation
and one-step reinforcement learning in 1,920 games.

<!-- leader -->
**[Medium](https://tinychess-1m.vercel.app/) and [RL v2](https://tinychess-1m.vercel.app/?model=rl2) tied for first** at
145.5/192 points each, or **1,883 performance Elo** against
three Stockfish settings. This is a fixed-engine benchmark, not a human rating.
The fixed experiment order breaks ties, making Medium the default. Its
3,085,187 parameters matched **54.91%** of human moves in
one forward pass. RL v2 solved the most puzzle lines: **2,582/4,096**.

Compared with the v1 leader, Medium's paired difference was **+102.1 [+18.3, +189.3] Elo**.
On 32 additional openings excluded from selection it was
**+34.9 [−59.1, +126.6] Elo**. Brackets are 95% opening-bootstrap
intervals. The new games leave the direction of the difference unresolved.
<!-- /leader -->

[![TinyChess inspecting a real position from a win against Stockfish, with candidate moves and attention from h4.](report/demo.png)](https://tinychess-1m.vercel.app/?study=mate)

## Try the model

[Open the live board](https://tinychess-1m.vercel.app/) or extract the
[offline ZIP](https://github.com/aayush0325/tinychess/releases/latest/download/TinyChess-demo.zip)
and open `index.html`. The [WebAssembly SIMD runtime](web/runtime.c) runs locally
in your browser. No Python, API key, GPU or chess engine is needed to play.

1. **Play.** Select a piece and its destination. The network replies with its
   highest-probability legal move. Start a new game to play Black or watch two
   models play. The [eight-step tour](https://tinychess-1m.vercel.app/?tour=1)
   opens every time you load the home board, online or offline. **Skip tour**
   restores your board. Use **Tour** to reopen it at any time.
2. **Intervene.** [Study a mate against Stockfish](https://tinychess-1m.vercel.app/?study=mate).
   Inspect `h4` at layer 6. The model gives more attention to `h7` than `h8`,
   but plays `Qh8#`. Select a single head, then *Mute this head*. This zeroes
   its contribution and reruns the network. Attention alone isn't a causal explanation.
3. **Find a regression.** [Study the missed mate after RL](https://tinychess-1m.vercel.app/?study=miss).
   Switch between the attack-feature and RL checkpoints. The supervised policy
   prefers `Qa8#`; fine-tuning moves `Qxf5` into first place. You can also load a
   FEN, replay any recorded game, or branch from a previous position.
4. **Solve a puzzle.** [Try mate in two as Black](https://tinychess-1m.vercel.app/?puzzle=000Zo).
   The board hides predictions while you solve. Open Puzzles to filter by
   difficulty or theme. The [complete study](https://tinychess-1m.vercel.app/study.html)
   includes derivations, worked examples and all experimental results.
5. **Look inside.** Trace the top move across layers, or map a hidden channel’s
   signed values across all 64 squares. Earlier layers use the final decoder as
   a diagnostic; only the final layer chooses the move.
6. **[Which knight attacks?](https://tinychess-1m.vercel.app/?study=knights)**
   On puzzle `00Lnf`, remove just the messages from attacking knights. The
   pieces-only network switches from mate to `Qxh6+`. Remove the other knights’
   messages instead and the mate stays first. This example was chosen for its
   large effect; the study reports the full matched comparison.

## Architecture

| Network | Parameters | Layers | Heads | Width | MLP |
|---|---:|---:|---:|---:|---:|
| Base | 1,062,595 | 6 | 4 | 128 | 384 |
| Medium | 3,085,187 | 8 | 6 | 192 | 576 |

Both use 2D rotary attention and learned square embeddings. The
network scores moves and predicts win/draw/loss directly from the current position.
Chess rules filter illegal actions. No board expansion, search or engine scoring
is used to choose a model move.

![The square encoder and six transformer blocks feed a move pointer and an independent outcome head.](report/architecture.png)

The same game illustrates why attention alone can be misleading. The queen's
final attention row favors h7, although the policy chooses h8. The demo lets
you compare the prediction before and after removing an attention head.

![The attention row for h4 at three depths in game 133.](report/attention.png)

## Results

<!-- ranking -->
| Checkpoint | Human top 1 | Novel top 1 | Puzzle lines | W–D–L | Elo fit (95%) | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|
| [Medium · 77M](models/medium/) | 54.91% | 55.10% | 59.86% | 134–23–35 | 1,883 (1,824–1,947) | 11.90 ms |
| [RL · v2](models/rl2/) | 53.11% | 53.47% | 63.04% | 129–33–30 | 1,883 (1,830–1,940) | 12.19 ms |
| [Pieces · 77M](models/pieces77/) | 53.64% | 53.62% | 55.98% | 130–24–38 | 1,861 (1,807–1,919) | 5.24 ms |
| [Stockfish student](models/distill/) | 53.71% | 54.03% | 62.77% | 122–32–38 | 1,836 (1,772–1,899) | 11.92 ms |
| [Attacks · 77M](models/attacks77/) | 53.65% | 53.73% | 57.96% | 120–22–50 | 1,795 (1,747–1,848) | 5.38 ms |
| [RL · v1](models/rl/) | 52.55% | 52.51% | 52.00% | 109–39–44 | 1,781 (1,717–1,845) | 5.22 ms |
| [Pieces · 40M](models/pieces/) | 52.85% | 52.73% | 53.88% | 110–29–53 | 1,758 (1,706–1,812) | 5.42 ms |
| [Attacks · 40M](models/attacks/) | 52.89% | 52.86% | 54.88% | 114–19–59 | 1,753 (1,693–1,815) | 5.25 ms |
<!-- /ranking -->

<!-- findings -->
Human accuracy uses 50,000 game-disjoint test positions. Novel excludes
boards seen in **any** of the 77 training shards, leaving 39,314 rows.
Puzzle accuracy requires the complete recorded line on 4,096 Lichess puzzles,
accepting alternative immediate mates. CPU medians include encoding, legal
filtering and ranking on one Ryzen 7 7435HS thread, 500 calls after 20 warmups.

The 77M pieces-only network reached **0.9978 AUROC** for
opponent attacks at layer four without attack features. Its layer 1,
head 4 put more attention on the attacking knight than the other
enemy knight in **100.0%** of 6,788 eligible
query pairs (ties count half). We selected the head and evaluated it on separate
boards. [Inspect the matched-piece interventions](https://tinychess-1m.vercel.app/study.html#chapter-14).
<!-- /findings -->

![Matched training curves on the same validation set.](report/learning.png)

### What did the transformer learn?

Frozen ridge probes predict attacks and absolute pins. To test causal effects,
I muted each head individually, then removed specific attacker-to-square messages
and compared them with messages from another enemy piece of the same type.
[Probes, head ablations, logit lens and calibration](results/v2-study.json)

![Opponent attack probes across layers, with a random initialization control.](report/probes.png)

### What changed after engine training?

In v1, the attack-feature checkpoint had the lowest validation move NLL. Starting from
that model, the one-step bandit used 393,216 on-policy samples across 98,304
training positions, leave-one-out advantages and a KL anchor. Stockfish 14.1
provided the rewards. In a separate 1,024-position audit, RL changed 97 moves:
44 improved the measured reward, 52 worsened it and one tied.
[Engine audit](results/audit.json)

For v2, Medium had the lowest supervised validation NLL. Stockfish 15.1 labeled
491,520 training positions; 20,480 teacher labels were reserved for selection.
The student ran 1,507 updates before the time cap. It solved **2,571 vs. 2,452**
puzzles for Medium and reduced large engine gaps (≥200 clipped cp) from 61 to 44
on the 1,024-board audit. Its estimated tournament performance fell from 1,883
to 1,836. Single-position improvement did not guarantee stronger play.

RL v2 starts from the student and doubles the reward search to 4,096 nodes,
increases the KL weight from 0.12 to 0.24 and replays teacher moves. Neither
RL run uses full-game self-play. RL v2 scored 7.5 more points than the student,
but the paired Elo difference (+47, interval −44 to +139) was inconclusive.
[Expanded audit](results/v2-benchmark.json) ·
[Puzzle breakdowns](results/puzzles/) · [Teacher targets](results/teacher.npz)

![Rating estimates with 95% intervals from resampling openings.](report/strength.png)

Each policy played both colors of 32 openings at UCI_Elo 1320, 1600 and 1900.
Stockfish 17.1 used one thread, 16 MiB hash and 10,000 nodes per move. We fit
the Elo expected-score curve to those settings and resampled whole openings
10,000 times. **The estimates are relative to this setup, not human ratings.**
The paired v1 RL difference was +28 Elo (95% interval: −65 to +118).
The main panel selects the default by points; the additional 384 games use
[32 different openings](https://github.com/aayush0325/tinychess/commit/1a42379)
to check it against RL v1. Training-seed variation is not included.
[Scoring code](tinychess/arena.py) · [Paired analysis](results/arena/paired.json)

### Cost and speed

<!-- cost -->
Total [metered Modal app usage](results/modal-costs.json) for both versions: **$7.32** before credits.
<!-- /cost -->

Supervised loops used H100s. The two new continuations took 639 and 631 seconds,
and Medium took 2,292 seconds. Distillation and policy-gradient training used
an L4. [Stage times, model sizes and CPU percentiles](https://tinychess-1m.vercel.app/study.html#chapter-17)

## Run locally

Python 3.12 was used for the local experiments. With `uv` on Linux:

```bash
git clone https://github.com/aayush0325/tinychess.git
cd tinychess
uv venv --python 3.12
source .venv/bin/activate
uv pip install 'torch==2.9.1+cpu' --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
python -m tinychess.play --human white  # tournament default
python -m tinychess.play --checkpoint models/rl/policy.pt --fen '2r2Bk1/1pqbpp2/p2p2p1/8/3nP1PQ/2P5/P1P5/1K1R1B1R w - - 1 21'
```

The original PyTorch checkpoints are included. For the standalone SafeTensors
release, see [the model card](https://huggingface.co/aayush0325/tinychess-1m).
The same loader supports both formats:

```bash
hf download aayush0325/tinychess-1m model.safetensors --local-dir dist/leader
python -m tinychess.play --checkpoint dist/leader/model.safetensors --human black
```

For engine matches, install [Stockfish](https://stockfishchess.org/download/).
The harness checks `STOCKFISH`, `PATH`, `/usr/games/stockfish` and the local
`.tools/usr/games/stockfish` in that order. An explicit `--engine` takes priority.

```bash
python -m tinychess.arena --checkpoint models/rl/policy.pt \
  --pairs 4 --levels 1320 1600 1900 --nodes 10000 --workers 2 --out results/quick
```

The full run uses `--pairs 32` per checkpoint. Each output directory contains
PGN and JSON. Weakened Stockfish randomizes play. `--holdout` uses the additional
32 confirmation openings and defaults to `results/confirmation/`. To recompute
the non-training evaluations from the published models:

```bash
uv pip install -r requirements-dev.txt
python -m tinychess.data --shards 1  # needs g++ and OpenMP
python -m tinychess.benchmark        # original audit, mating positions
python -m tinychess.evaluate         # expands the audit with Stockfish 17.1
python -m tinychess.puzzles          # downloads one pinned Lichess puzzle shard
python -m tinychess.evaluate --timing-only  # run without concurrent matches
python -m tinychess.compare          # paired intervals and leaderboard from match records
```

`evaluate` caches engine scores in `results/v2-audit.json`. For a new set of
weights, start in a fresh results directory with the original benchmark files
and no v2 audit cache. Rebuild the release only with a complete set of records.

## Reproduce training on Modal

Source: [Chessnet Lichess 2000+ positions](https://huggingface.co/datasets/nikaata007/chessnet-lichess-2000plus),
CC0, revision `ecba752c60e34f2d76ce1022d4f82641ecd26390`. Data from the
[Lichess open database](https://database.lichess.org/), October 2026. The dataset
uses player ratings ≥2000, base time ≥180 seconds and game-disjoint splits.
The v1 runs use shards 0–39; v2 adds 40–76. Both use the first 50,000 validation/test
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

### Scaling and engine refinement (v2)

These commands start from the shipped v1 checkpoints. For an independent rerun,
upload your own three `rerun/models` folders instead. An H100 trains Medium from
scratch; the matched base pair resumes from weights with fresh optimizers. The
teacher stage is CPU-only. Distillation and one-step RL run on an L4. The final
H100 job evaluates all policies and fits frozen readouts.

```bash
modal run modal_v2.py::stage
for tag in pieces attacks rl; do
  modal volume put tinychess-v2-77m "models/$tag" "/models/$tag"
done
modal run modal_v2.py::scale --group base
modal run modal_v2.py::scale --group medium
modal run modal_v2.py::teacher
modal run modal_v2.py::refine
modal run modal_v2.py::probe
python fetch_models.py pieces77 attacks77 medium distill rl2 --destination rerun/models
modal volume get tinychess-v2-77m v2-study.json rerun/v2-study.json
modal volume get tinychess-v2-77m teacher.npz rerun/teacher.npz
modal volume delete tinychess-v2-77m
```

To reuse the exact Stockfish 15.1 targets instead of rerunning `::teacher`,
use `modal volume put tinychess-v2-77m results/teacher.npz /teacher.npz`.
The archive contains indices in training shard 2 and slots in each packed legal
list, plus the engine version and human agreement. It does not contain games.
Check the saved histories for actual step counts if a job hits its time cap.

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
python update_docs.py
python build_report.py
python export_hub.py
```

`tests/test_web.py` compares WASM against PyTorch on all eight checkpoints,
including castling, en passant, underpromotions and Black-to-move orientation.
The 17-page report and its responsive HTML edition combine generated figures,
KaTeX equations and tables with a written
interpretation of this run. Update the prose and illustrative games for a new
experiment. The Hub exporter verifies exact parameter equality for each variant
and writes the release and SHA-256 manifest to `dist/hub/`, including the same
offline ZIP as the GitHub release. Run `python package_demo.py` to build just
the browser archive and its manifest, `dist/TinyChess-demo.zip` and `dist/SHA256SUMS`.
Use each published manifest to verify its downloads. Rebuilding can change
file hashes even with identical parameters because SafeTensors metadata keys
can appear in a different order and the PDF and ZIP include timestamps.

For static hosting, serve `web/` without `node_modules/`. The root `vercel.json`
uses the prebuilt assets. `?study=mate`, `?study=miss` and `?study=knights`
open the positions discussed in the paper. Links to a specific study, model,
puzzle or `#results` bypass the walkthrough. Use `?tour=1` to force the tour
or [`?tour=0`](https://tinychess-1m.vercel.app/?tour=0) to go straight to play.

## Code map

| Path | Responsibility |
|---|---|
| [`tinychess/encoding.py`](tinychess/encoding.py), [`pack.cpp`](tinychess/pack.cpp) | Mover-relative tokens, Chessnet conversion, native attack and legal-move generation |
| [`model.py`](tinychess/model.py), [`learn.py`](tinychess/learn.py) | 2D RoPE, pointer policy, outcome head, bfloat16 and CUDA graphs |
| [`rl.py`](tinychess/rl.py) | Sampled actions, parallel engine rewards and policy gradients |
| [`teacher.py`](tinychess/teacher.py), [`refine.py`](tinychess/refine.py) | Stockfish targets, distillation and RL v2 |
| [`study.py`](tinychess/study.py) | Board-overlap filtering, ridge probes, head knockout and input ablations |
| [`research.py`](tinychess/research.py), [`circuits.py`](tinychess/circuits.py) | Calibration, pin labels, logit lens and matched message removal |
| [`puzzles.py`](tinychess/puzzles.py), [`evaluate.py`](tinychess/evaluate.py) | Tactical lines, clipped engine gaps and CPU benchmark |
| [`arena.py`](tinychess/arena.py), [`compare.py`](tinychess/compare.py) | Engine matches, PGNs, Elo fits and paired bootstrap |
| [`web/`](web/) | Offline play, game review, attention and live head intervention |

Inspired by Ruoss et al., [*Amortized Planning with Large-Scale Transformers:
A Case Study on Chess*](https://arxiv.org/abs/2402.04494). This project uses
human behavioral cloning followed by a one-step RL experiment, rather than
replicating their large-scale action-value distillation. See [credits](web/CREDITS.md).
