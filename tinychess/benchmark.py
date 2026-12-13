"""CPU latency, held-out mating finishes and a matched engine-reward audit."""

import json
import math
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import chess
import chess.engine
import numpy as np
import torch

from .encoding import action, board_from_record, chessnet_actions
from .engine import open_engine
from .model import load
from .play import predict

TAGS = ("pieces", "attacks", "rl")


def mate_positions(records):
    """Keep positions where the recorded human move was mate. Accept any mating reply."""
    table = chessnet_actions()
    for r in records:
        board = board_from_record(r)
        target = table[r["move"]]
        played = next(m for m in board.legal_moves if action(m, board.turn) == target)
        board.push(played)
        if board.is_checkmate():
            board.pop()
            yield board, played


def tactics(records, models):
    rows = []
    for board, played in mate_positions(records):
        row = {"fen": board.fen(), "human": played.uci()}
        for tag, model in models.items():
            ranking, _ = predict(model, board)
            move = ranking[0][0]
            row[tag] = board.san(move)
        rows.append(row)
    return rows


def audit_chunk(tasks):
    """Identical post-move node budget and cleared hash for each distinct choice."""
    with open_engine() as engine:
        for row in tasks:
            board = chess.Board(row["fen"])
            pov = board.turn
            cp = {}
            for move in sorted(set(row["choices"].values())):
                board.push_uci(move)
                if end := board.outcome():
                    cp[move] = 0 if end.winner is None else (100000 if end.winner == pov else -100000)
                else:
                    report = engine.analyse(board, chess.engine.Limit(nodes=10000), game=object())
                    cp[move] = report["score"].pov(pov).score(mate_score=100000)
                board.pop()
            row["cp"] = {tag: cp[move] for tag, move in row["choices"].items()}
    return tasks


def audit(records, models, n=1024, workers=5):
    rows = []
    for r in records:
        if not 12 <= r["ply"] < 100:
            continue
        board = board_from_record(r)
        if board.legal_moves.count() < 2:
            continue
        choices = {tag: predict(m, board)[0][0][0].uci() for tag, m in models.items()}
        rows.append({"fen": board.fen(), "choices": choices})
        if len(rows) == n:
            break
    with get_context("spawn").Pool(workers) as pool:
        parts = pool.map(audit_chunk, [rows[i::workers] for i in range(workers)])
    return [row for part in parts for row in part]


def latency(model, records):
    boards = [board_from_record(r) for r in records[:520]]
    ms = []
    for board in boards:
        start = perf_counter()
        predict(model, board)
        ms.append((perf_counter() - start) * 1000)
    return {f"p{q}_ms": float(np.percentile(ms[20:], q)) for q in (50, 95)}


def main():
    torch.set_num_threads(1)
    out = Path("results")
    out.mkdir(exist_ok=True)
    test = np.load("data/shards/test-00000.npy", mmap_mode="r")[:50000]
    models = {tag: load(f"models/{tag}/policy.pt") for tag in TAGS}
    summary = {"latency": {tag: latency(m, test) for tag, m in models.items()}}
    mates = tactics(test, models)
    summary["mate_positions"] = len(mates)
    summary["mates_found"] = {tag: sum(r[tag].endswith("#") for r in mates) for tag in TAGS}
    (out / "mates.json").write_text(json.dumps(mates, indent=2) + "\n")
    audit_rows = audit(test, models)
    (out / "audit.json").write_text(json.dumps(audit_rows, indent=2) + "\n")
    parent = json.loads(Path("models/rl/history.json").read_text())["source"]
    diff = np.array(
        [math.tanh(r["cp"]["rl"] / 350) - math.tanh(r["cp"][parent] / 350) for r in audit_rows]
    )
    boot = np.random.default_rng(42).choice(diff, (5000, len(diff))).mean(1)
    summary["audit"] = {
        "positions": len(diff),
        "parent": parent,
        "changed": sum(r["choices"]["rl"] != r["choices"][parent] for r in audit_rows),
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "reward_delta": float(diff.mean()),
        "bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }
    print(json.dumps(summary, indent=2))
    (out / "benchmark.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
