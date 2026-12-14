"""Evaluate recorded solution lines on Lichess puzzles. Inference only."""

import argparse
import hashlib
import json
from pathlib import Path

import chess
import numpy as np
import torch

from .encoding import action, encode
from .experiments import TAGS, checkpoint
from .model import load

REVISION = "461725966ea46898ec6481372a6326de3281bfbd"
SOURCE = "Lichess/chess-puzzles"
FILENAME = "data/train-00000-of-00003.parquet"
DIGEST = "5352e3bff4d6163851c07a0cc922b1ff72875cc6f75d994bdfc3272a37ca9e87"
THEMES = ("mateIn1", "mateIn2", "mateIn3", "fork", "pin", "skewer", "discoveredAttack", "endgame")
COUNT = 4096


def read_puzzles():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = Path("data/puzzles") / FILENAME
    if not path.exists():
        hf_hub_download(
            SOURCE, FILENAME, repo_type="dataset", revision=REVISION, local_dir="data/puzzles"
        )
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Puzzle shard checksum mismatch")
    return next(pq.ParquetFile(path).iter_batches(batch_size=COUNT)).to_pylist()


def positions(puzzles):
    """The first UCI move is the opponent's blunder. Only odd indices are solver moves."""
    tokens, rows, samples = [], [], []
    for idx, puzzle in enumerate(puzzles):
        board = chess.Board(puzzle["FEN"])
        line = puzzle["Moves"].split()
        for i, uci in enumerate(line):
            if i % 2:
                moves = list(board.legal_moves)
                ids = [action(move, board.turn) for move in moves]
                rows.append((idx, i, ids, [m.uci() for m in moves], board.fen(), uci))
                tokens.append(encode(board))
                if i == 1:
                    samples.append(
                        {
                            "id": puzzle["PuzzleId"],
                            "rating": puzzle["Rating"],
                            "fen": board.fen(),
                            "line": line[1:],
                            "themes": puzzle["Themes"],
                        }
                    )
            board.push_uci(uci)
    return torch.from_numpy(np.stack(tokens)), rows, samples


def is_mate(fen, uci):
    board = chess.Board(fen)
    board.push_uci(uci)
    return board.is_checkmate()


@torch.inference_mode()
def solve(model, puzzles, tokens, rows):
    first = np.zeros(len(puzzles), dtype=bool)
    solved = np.ones_like(first)
    finished = np.zeros_like(first)
    picks = []
    for offset in range(0, len(rows), 128):
        logits = model(tokens[offset : offset + 128])[0].numpy()
        for scores, (idx, ply, ids, moves, fen, answer) in zip(logits, rows[offset : offset + 128]):
            if finished[idx] or not solved[idx]:
                continue
            chosen = moves[scores[ids].argmax()]
            finished[idx] = is_mate(fen, chosen) if chosen != answer else False
            solved[idx] = chosen == answer or finished[idx]
            if ply == 1:
                picks.append(chosen)
                first[idx] = solved[idx]
    if len(picks) != len(puzzles):
        raise ValueError("Every puzzle must have a solver move")

    def summarize(mask):
        mask = np.array(mask, dtype=bool)
        return {
            "count": int(mask.sum()),
            "first": int(first[mask].sum()),
            "solved": int(solved[mask].sum()),
        }

    buckets = {theme: summarize([theme in p["Themes"] for p in puzzles]) for theme in THEMES}
    for low, high in [(0, 1200), (1200, 1600), (1600, 2000), (2000, 10000)]:
        buckets[f"{low}-{high - 1}"] = summarize([low <= p["Rating"] < high for p in puzzles])
    return {"all": summarize(np.ones_like(first)), "buckets": buckets, "demo_picks": picks[:48]}


def main(tags):
    torch.set_num_threads(4)
    puzzles = read_puzzles()
    tokens, rows, samples = positions(puzzles)
    folder = Path("results/puzzles")
    folder.mkdir(exist_ok=True, parents=True)
    for tag in tags:
        result = solve(load(checkpoint(tag)), puzzles, tokens, rows)
        print(tag, result["all"], flush=True)
        (folder / f"{tag}.json").write_text(json.dumps(result, indent=2) + "\n")
    info = {
        "source": SOURCE,
        "revision": REVISION,
        "file": FILENAME,
        "count": len(puzzles),
        "samples": samples,
    }
    (folder / "sample.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    main(parser.parse_args().tags)
