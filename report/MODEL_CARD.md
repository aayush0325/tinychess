---
library_name: pytorch
datasets:
  - nikaata007/chessnet-lichess-2000plus
  - Lichess/chess-puzzles
tags:
  - chess
  - lichess
  - transformer
  - reinforcement-learning
  - imitation-learning
  - knowledge-distillation
  - interpretability
  - stockfish
  - webassembly
metrics:
  - accuracy
model-index:
  - name: TinyChess v2 (Medium · 77M)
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
            value: 0.54908
          - type: accuracy
            name: Top-3 accuracy
            value: 0.82982
---

# TinyChess v2 · Search-free chess transformers

**[Play](https://tinychess-1m.vercel.app/) ·
[Board tour](https://tinychess-1m.vercel.app/?tour=1) ·
[Study & formulas](https://tinychess-1m.vercel.app/study.html) ·
[PDF](https://tinychess-1m.vercel.app/report.pdf) ·
[Code](https://github.com/aayush0325/tinychess) ·
[Offline ZIP](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/TinyChess-demo.zip)**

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

TinyChess compares human imitation, Stockfish distillation and one-step
reinforcement learning. Each model ranks legal moves and predicts win, draw
and loss for the player to move. The interactive board includes model battles,
4,096 puzzles, 1,920 recorded games and an attention inspector.

The eight-step tour opens on every visit to the home board. Choose **Skip tour**
to play or **Tour** to restart it. To run offline, extract `TinyChess-demo.zip`
and open `index.html` in a modern browser.

## Choose weights

<!-- weights -->
Default file: [`model.safetensors`](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/model.safetensors)
(`medium`, 3,085,187 parameters, FP32). Other weights live in
`<checkpoint ID>/model.safetensors`. The table links directly to all eight files.
Use `--revision v2.0.1` for this release or `--revision v1.0.0` for the original
1.06M attack-feature default. The repository name predates the larger variant.
<!-- /weights -->

<!-- ranking -->
| Checkpoint | Human top 1 | Novel top 1 | Puzzle lines | W–D–L | Elo fit (95%) | CPU p50 |
|---|---:|---:|---:|---:|---:|---:|
| [Medium · 77M](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/model.safetensors) | 54.91% | 55.10% | 59.86% | 134–23–35 | 1,883 (1,824–1,947) | 11.90 ms |
| [RL · v2](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/rl2/model.safetensors) | 53.11% | 53.47% | 63.04% | 129–33–30 | 1,883 (1,830–1,940) | 12.19 ms |
| [Pieces · 77M](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/pieces77/model.safetensors) | 53.64% | 53.62% | 55.98% | 130–24–38 | 1,861 (1,807–1,919) | 5.24 ms |
| [Stockfish student](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/distill/model.safetensors) | 53.71% | 54.03% | 62.77% | 122–32–38 | 1,836 (1,772–1,899) | 11.92 ms |
| [Attacks · 77M](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/attacks77/model.safetensors) | 53.65% | 53.73% | 57.96% | 120–22–50 | 1,795 (1,747–1,848) | 5.38 ms |
| [RL · v1](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/rl/model.safetensors) | 52.55% | 52.51% | 52.00% | 109–39–44 | 1,781 (1,717–1,845) | 5.22 ms |
| [Pieces · 40M](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/pieces/model.safetensors) | 52.85% | 52.73% | 53.88% | 110–29–53 | 1,758 (1,706–1,812) | 5.42 ms |
| [Attacks · 40M](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/attacks/model.safetensors) | 52.89% | 52.86% | 54.88% | 114–19–59 | 1,753 (1,693–1,815) | 5.25 ms |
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

| ID | Parameters | Inputs and training |
|---|---:|---|
| `pieces`, `pieces77` | 1,062,595 | Pieces and special rights, supervised on 40M or 77M positions. |
| `attacks`, `attacks77` | 1,062,595 | Matched training with 12 geometric attack flags. |
| `rl` | 1,062,595 | Attacks 40M plus sampled Stockfish rewards. |
| `medium` | 3,085,187 | Attack features, 77M positions from scratch. |
| `distill` | 3,085,187 | Medium plus engine targets, human labels and KL anchoring. |
| `rl2` | 3,085,187 | Student plus sampled rewards and teacher replay. |

## Run on CPU

The SafeTensors files contain the model configuration. Use the included PyTorch
loader for the board encoding, architecture and legal mask. Stockfish is not
required. Tested with Python 3.12.

```bash
python -m pip install "huggingface-hub>=1,<3"
hf download aayush0325/tinychess-1m --local-dir tinychess-1m \
  --include 'tinychess/*.py' --include requirements.txt --include model.safetensors
cd tinychess-1m
python -m pip install -r requirements.txt
python -m tinychess.play --checkpoint model.safetensors --human white
```

Or inspect one position:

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
```

<!-- moves -->
The default checkpoint's first three moves here are `Qh8#` 76.8%, `Qh7+` 15.0%, `Rxd4` 2.5%.
<!-- /moves -->

In this [recorded game](https://tinychess-1m.vercel.app/?study=mate), Attacks 40M
gave `Qh8#` 59.8% probability. Its queen's final attention row put more weight
on **h7** than **h8**. Select a head and use *Mute this head* to test the effect
of removing its contribution.

![Attention from h4 at three layers of Attacks 40M](report/attention.png)

## Architecture

Each of 64 tokens encodes a square as a 16-way occupant code (including castling
rights and en passant) with optional attack flags. When Black moves, ranks reflect
and colors swap. Both sizes use pre-layer normalization, learned square embeddings,
2D RoPE on queries and keys, 32 channels per head and GELU MLPs.

- Base: 6 layers, width 128, 4 heads and MLP width 384.
- Medium: 8 layers, width 192, 6 heads and MLP width 576.
- Move pointer: source–destination products yield 64 × 88 logits including
  24 extra underpromotion keys. Normalize over **legal moves only**.
- Mean pooling feeds the human outcome classifier. Its prediction is not a
  centipawn evaluation or a search value and does not select a move.

![Architecture of the base model and predictions in game 133](report/architecture.png)

## Training and data

Source: [Chessnet Lichess 2000+](https://huggingface.co/datasets/nikaata007/chessnet-lichess-2000plus/tree/ecba752c60e34f2d76ce1022d4f82641ecd26390)
(CC0, October 2026). Both players rated ≥2000, base time ≥180 seconds.
Games split before shuffling. First 77 full training shards, first 50,000
validation and test rows. Objective: human legal-move cross-entropy plus
0.25 times outcome cross-entropy.

**Supervised:** the matched pair used seed 42, 40,000 updates of 1,000 rows
and AdamW at peak 0.0015. Both continued on 37M fresh rows with new optimizers
at peak 0.00045. Medium trained on 77M from scratch at peak 0.00115.
Both v2 stages used seed 44. The schedule changes with model size.

![Validation accuracy over 77 million examples](report/learning.png)

**Distillation:** Medium had the lowest validation move NLL. Stockfish 15.1 at
6,144 nodes supplied one target for each of 491,520 training rows. We held out
20,480 teacher labels for selection. The loss mixes 70% teacher and 30% human
cross-entropy with 0.2 KL to Medium. The time cap stopped training at update
1,507 of 1,840. Teacher agreement rose from 46.61% to 49.25%.

**RL:** sample four moves per board with replacement, subtract the mean of the
other three rewards and optimize a one-step policy gradient. Reward is `tanh(cp / 350)`
from the original mover’s perspective, with terminal win/draw/loss rewards +1/0/−1.
RL v1 used 512 updates of 192 boards, Stockfish 14.1 at 2,048 nodes and a 0.12 KL
anchor. RL v2 used 1,024 updates of 192 boards, 4,096 nodes, 0.24 KL to the
student and 0.08 teacher replay. Neither run used self-play.

## Evaluation and limits

![Stockfish results with opening-bootstrap intervals](report/strength.png)

Each model played 192 games against Stockfish 17.1: 32 openings, both colors,
UCI_Elo 1320/1600/1900, one thread, 16 MiB hash, 10,000 nodes per move.
The public default maximizes main-panel points (1 per win, ½ per draw).
Medium won five more games than RL v2 but drew ten fewer. RL v2 minus Medium
was 0 Elo (paired 95% interval −81 to +76).
The [confirmation panel](https://huggingface.co/aayush0325/tinychess-1m/tree/main/results/confirmation)
adds 384 games. Rating intervals resample entire openings 10,000 times.
They omit calibration error, training seeds and the effect of choosing the
highest of eight noisy measurements.

The [Lichess puzzles](https://huggingface.co/datasets/Lichess/chess-puzzles/tree/461725966ea46898ec6481372a6326de3281bfbd)
are for **evaluation only**. We took the first 4,096 rows of shard zero, applied
the opponent’s blunder, then required recorded solver moves against recorded
replies. Alternative immediate mates count; other winning moves can be marked
wrong. Puzzle overlap with human game positions was not ruled out.

![Tactical lines and themes by checkpoint](report/tactics.png)

On a separate 1,024-position Stockfish 17.1 audit, large clipped deficits
(≥200 cp) fell from 61 for Medium to 44 for its student, while match points
fell. [Study a missed mate after v1 RL](https://tinychess-1m.vercel.app/?study=miss).
Only standard chess was tested. There are no clocks, player ratings or
repetition history. The human outcomes include time forfeits.

![Frozen opponent-attack probes by depth](report/probes.png)

We fit frozen ridge probes on 8,192 training boards and evaluated on 4,096
novel boards. Decodability differs from causal use. The study removes whole
heads and individual messages from attacking pieces. It also measures pin
decoding, layer-by-layer agreement and outcome calibration.

[Try the knight experiment](https://tinychess-1m.vercel.app/?study=knights).
In Pieces 77M, removing the attacking knights’ messages raised move NLL by
0.2544 nats across 556 eligible boards, versus 0.0036 for the other knights.
The interactive puzzle is a separate illustration selected for its large effect.

[Full evaluation files](https://huggingface.co/aayush0325/tinychess-1m/tree/main/results) ·
[Paper](https://huggingface.co/aayush0325/tinychess-1m/resolve/main/report.pdf) ·
[Checksums](https://huggingface.co/aayush0325/tinychess-1m/blob/main/SHA256SUMS).
Project by [Aayush Khanna](https://github.com/aayush0325). Inspired by
[Ruoss et al. (2024)](https://arxiv.org/abs/2402.04494).
[Credits](https://github.com/aayush0325/tinychess/blob/main/web/CREDITS.md).
