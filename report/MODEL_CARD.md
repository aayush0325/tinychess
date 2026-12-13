---
library_name: pytorch
datasets:
  - nikaata007/chessnet-lichess-2000plus
tags:
  - chess
  - lichess
  - transformer
  - reinforcement-learning
  - imitation-learning
  - interpretability
  - stockfish
  - webassembly
metrics:
  - accuracy
model-index:
  - name: TinyChess 1M (attack features)
    results:
      - task:
          type: other
          name: Legal chess move prediction
        dataset:
          name: Chessnet Lichess 2000+ (first 50,000 test positions)
          type: nikaata007/chessnet-lichess-2000plus
          split: test
          revision: ecba752c60e34f2d76ce1022d4f82641ecd26390
        metrics:
          - type: accuracy
            name: Top-1 accuracy
            value: 0.5289
          - type: accuracy
            name: Top-3 accuracy
            value: 0.8124
---

# TinyChess 1M

**[Offline demo (ZIP)](https://github.com/aayush0325/tinychess/releases/latest/download/TinyChess-demo.zip) ·
[Research report](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/report.pdf) ·
[Training and evaluation code](https://github.com/aayush0325/tinychess)**

TinyChess ranks legal chess moves in one forward pass on a CPU. Its **1,062,595
parameters** fit in about 4.1 MiB at full precision. This release contains two
matched supervised models trained from scratch and a third fine-tuned with
Stockfish rewards. Each model also predicts win, draw and loss for the player
to move.

In [game 133](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/results/arena/attacks.pgn), the default model
gave `Qh8#` 59.8% probability. The queen's final attention row put more weight
on **h7** than **h8**. Extract the demo ZIP, open `index.html` and choose
*Study a mate against Stockfish* to mute any of the 24 heads and rerun the model
on that exact position.

![Attention from h4 in the recorded mating position at layers 1, 4 and 6](report/attention.png)

## Which weights should I use?

| File | Inputs and training | Best use |
|---|---|---|
| [model.safetensors](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/model.safetensors) | Pieces, special rights and attack flags | Default. Lowest supervised validation move NLL. |
| [pieces/model.safetensors](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/pieces/model.safetensors) | Pieces and special rights only | Study how the network represents attacks without explicit flags. |
| [rl/model.safetensors](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/rl/model.safetensors) | Default model plus 512 policy-gradient updates | Compare engine feedback against human imitation. |

Each file embeds its architecture configuration. All weights are FP32. This is
a custom PyTorch model; use the included `tinychess` package for encoding and
legal masking. There is no dependency on Stockfish at inference time.

## Run on CPU

The following downloads just the default checkpoint, inference code and package
requirements into a local directory. Tested with Python 3.12.

```bash
python -m pip install "huggingface-hub>=1,<3"
hf download aayush0325/tinychess-1m --local-dir tinychess-1m \
  --include 'tinychess/*.py' --include requirements.txt --include model.safetensors
cd tinychess-1m
python -m pip install -r requirements.txt
python -m tinychess.play --checkpoint model.safetensors --human white
```

Or run the following from the downloaded directory:

```python
import chess
import torch
from tinychess.model import load
from tinychess.play import predict

torch.set_num_threads(1)
model = load("model.safetensors")
board = chess.Board("2r2Bk1/1pqbpp2/p2p2p1/8/3nP1PQ/2P5/P1P5/1K1R1B1R w - - 1 21")
moves, wdl = predict(model, board)
for move, probability in moves[:3]:
    print(board.san(move), f"{probability:.1%}")
# Qh8# 59.8%
# Qh7+ 23.6%
# Rxd4 6.7%
```

To try another checkpoint in the same directory, download `pieces/model.safetensors`
or `rl/model.safetensors` with `hf download aayush0325/tinychess-1m <file> --local-dir .`
and pass the file path to `load`.

## Architecture

![A 64-square board feeds six attention blocks, a move pointer and an outcome head](report/architecture.png)

The mover's pieces always advance toward rank eight. Black-to-move positions
are rank-reflected and color-swapped. Each token contains a 16-way code for
occupancy, castling rights or en passant. The attack variant adds 12 geometric
flags (six piece types per side, including pinned defenders). The pieces-only
variant masks all 12 flags before the input projection.

- Six pre-layer-norm blocks, width 128, four heads, GELU MLP width 384.
- Learned square embeddings plus 2D RoPE on queries and keys: half of each
  32-dimensional head rotates by file and half by rank.
- A source–destination dot product yields 64 × 88 logits, including 24 extra
  underpromotion keys. Normalize **only over legal actions** for the current board.
- Mean pooling feeds a three-class human outcome predictor. This estimate is
  independent of the selection rule for moves and is not a centipawn score.

## Evaluation

| Model | Top 1 | Top 3 | Move NLL | Novel top 1 | Mate found | CPU median |
|---|---:|---:|---:|---:|---:|---:|
| Pieces only | 52.85% | 81.18% | 1.432 | 52.74% | 94/112 | 5.31 ms |
| Attack features | 52.89% | 81.24% | 1.430 | 52.84% | 95/112 | 5.27 ms |
| After RL | 52.55% | 80.96% | 1.521 | 52.49% | 90/112 | 5.22 ms |

Top-k measures agreement with the human move on 50,000 game-disjoint test rows.
Uniform legal play gives 6.05% expected top 1. NLL is in nats. A 64-bit board
fingerprint excluded training matches, leaving 39,915 novel rows. The mate
subset consists of positions where the human delivered checkmate. CPU timings
include encoding and legal ranking on one Ryzen 7 7435HS thread, batch one,
500 calls after 20 warmups.

![Protocol-relative Elo estimates and opening-bootstrap intervals](report/strength.png)

Each model played 192 games against Stockfish 17.1: 32 openings with colors
reversed at each UCI_Elo setting, one thread, 16 MiB hash, 10,000 nodes per
move. Cells show **wins / draws / losses** from the model's perspective.

| Model | 1320 | 1600 | 1900 |
|---|---:|---:|---:|
| Pieces only | 48 / 10 / 6 | 35 / 11 / 18 | 27 / 8 / 29 |
| Attack features | 55 / 6 / 3 | 38 / 7 / 19 | 21 / 6 / 37 |
| After RL | 54 / 4 / 6 | 38 / 10 / 16 | 17 / 25 / 22 |

The performance rating fits the Elo expected-score curve to the requested engine
settings. It is **not a FIDE or Lichess rating**. The paired 95% interval for the
RL gain includes zero. Against the 1900 setting, RL scored more points despite
winning fewer games: 14 of its 25 draws were threefold repetitions. On a separate
1,024-position audit, RL changed 97 greedy choices; 44 improved the engine reward,
52 worsened it and one tied. To see a regression, open *Games → Study the missed
mate after RL* in the demo.

## Training and data

Data from the [Lichess open database](https://database.lichess.org/), via
[Chessnet Lichess 2000+](https://huggingface.co/datasets/nikaata007/chessnet-lichess-2000plus/tree/ecba752c60e34f2d76ce1022d4f82641ecd26390)
(CC0, October 2026). Both players were rated at least 2000. The dataset
splits by game before shuffling. We used the first 40 training shards and the
first 50,000 validation and test positions each.

Both supervised runs used seed 42 and the same 40M positions in the same order:
40,000 updates of 1,000 positions each, AdamW, peak learning rate 0.0015,
1,000-step warmup followed by cosine decay. The loss adds 0.25 times outcome
cross-entropy to legal move cross-entropy.

![Validation move accuracy from 4 million through 40 million positions](report/learning.png)

RL used 98,304 training rows from plies 12–99, four sampled legal moves per
position, and a leave-one-out baseline. Stockfish 14.1 scored the resulting
boards at 2,048 nodes. The reward was `tanh(cp / 350)` from the mover's
perspective, with terminal wins, draws and losses worth +1, 0 and −1.
The KL penalty to the frozen parent had weight 0.12. This is a one-step
contextual bandit, with no self-play or multi-turn credit assignment.

## What did the network learn?

![Linear decoding of whether a square is attacked, compared to an untrained transformer](report/probes.png)

A ridge probe fitted on the frozen pieces-only network reached **0.9982 AUROC**
at layer four for opponent attacks, versus 0.8244 at random initialization. We
fit on the squares of 8,192 train boards and evaluated on 4,096 novel boards.
That makes the information easy to read out. It does not show how the policy
uses it. Separately, muting layer 1 head 1 increased move NLL by 0.726 nats in
the pieces-only model, the largest effect among 24 individual interventions.

## Scope and artifacts

Use for human-move prediction, offline play and interpretability experiments.
Only standard chess was evaluated. The model has no clocks, player ratings or
repetition history, can miss forced mates, and has no search to correct errors.
The outcome head reflects the training population, including time forfeits.
Single-seed comparisons do not quantify variation across training runs.

The [files](https://huggingface.co/aayush0325/tinychess-1m/tree/main) include
per-checkpoint histories, `config.json`, `SHA256SUMS`, the
[paper](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/report.pdf),
[probe and ablation results](https://huggingface.co/aayush0325/tinychess-1m/blob/main/results/study.json)
and [all 576 games](https://huggingface.co/aayush0325/tinychess-1m/tree/main/results/arena).
Project by [Aayush Khanna](https://github.com/aayush0325), inspired by
[Ruoss et al. (2024)](https://arxiv.org/abs/2402.04494).
Chess diagrams use Colin M. L. Burnett's pieces via python-chess. See
[credits](https://github.com/aayush0325/tinychess/blob/main/web/CREDITS.md).
