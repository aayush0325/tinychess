"""Incremental CPU benchmarks on frozen weights; reuse v1 positions and cached engine scores."""

import argparse
import json
import math
from multiprocessing import get_context
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

from .benchmark import latency
from .engine import open_engine
from .experiments import TAGS, checkpoint
from .model import load
from .play import predict

AUDIT = Path("results/v2-audit.json")
BENCHMARK = Path("results/v2-benchmark.json")


def engine_scores(chunk):
    with open_engine() as engine:
        if engine.id["name"] != "Stockfish 17.1":
            raise ValueError("Use Stockfish 17.1 to extend the existing audit")
        limit = chess.engine.Limit(nodes=10000)
        for row in chunk:
            board = chess.Board(row["fen"])
            candidates, scores = row["choices"], row["cp"]
            if "engine" not in candidates:
                candidates["engine"] = engine.play(board, limit, game=object()).move.uci()
            cache = {candidates[k]: v for k, v in scores.items()}
            for tag, uci in candidates.items():
                if uci not in cache:
                    side = board.turn
                    board.push_uci(uci)
                    if end := board.outcome():
                        cache[uci] = (
                            0 if end.winner is None else (100000 if end.winner == side else -100000)
                        )
                    else:
                        analysis = engine.analyse(board, limit, game=object())
                        cache[uci] = analysis["score"].pov(side).score(mate_score=100000)
                    board.pop()
                scores[tag] = cache[uci]
    return chunk


def analyze(rows, tag, reference):
    def cp(name):
        return np.array([r["cp"][name] for r in rows], dtype=float)

    clipped_loss = np.maximum(0, cp("engine").clip(-1000, 1000) - cp(tag).clip(-1000, 1000))
    diff = np.array(
        [math.tanh(x / 350) - math.tanh(y / 350) for x, y in zip(cp(tag), cp(reference))]
    )
    samples = np.random.default_rng(42).choice(diff, (5000, len(rows))).mean(1)
    return {
        "reference": reference,
        "changed": sum(r["choices"][tag] != r["choices"][reference] for r in rows),
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "reward_delta": float(diff.mean()),
        "bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "engine_agreement": sum(r["choices"][tag] == r["choices"]["engine"] for r in rows)
        / len(rows),
        "clipped_cp_gap": float(clipped_loss.mean()),
        "gap_ge_200": int((clipped_loss >= 200).sum()),
    }


def main(tags, workers):
    torch.set_num_threads(1)
    test = np.load("data/shards/test-00000.npy", mmap_mode="r")
    audit = json.loads((AUDIT if AUDIT.exists() else Path("results/audit.json")).read_text())
    summary = json.loads(BENCHMARK.read_text()) if BENCHMARK.exists() else {}
    mates = json.loads(Path("results/mates.json").read_text())
    for tag in tags:
        model = load(checkpoint(tag))
        times = latency(model, test)
        for row in mates:
            board = chess.Board(row["fen"])
            row[tag] = board.san(predict(model, board)[0][0][0])
        for row in audit:
            if tag not in row["choices"]:
                row["choices"][tag] = predict(model, chess.Board(row["fen"]))[0][0][0].uci()
        summary[tag] = {
            "latency": times,
            "mates": sum(r[tag].endswith("#") for r in mates),
            "mate_positions": len(mates),
            "params": sum(p.numel() for p in model.parameters()),
        }
        print(tag, summary[tag], flush=True)
    chunks = np.array_split(np.array(audit, dtype=object), workers)
    with get_context("spawn").Pool(workers) as pool:
        audit = [e for part in pool.map(engine_scores, [list(c) for c in chunks]) for e in part]
    for tag in summary:
        info = json.loads((checkpoint(tag).parent / "history.json").read_text())
        ref = info.get("parent") or info.get("source") or "attacks"
        summary[tag]["audit"] = analyze(audit, tag, ref)
        summary[tag]["vs_v1"] = analyze(audit, tag, "rl")
    AUDIT.write_text(json.dumps(audit, indent=2) + "\n")
    BENCHMARK.write_text(json.dumps(summary, indent=2) + "\n")
    Path("results/mates.json").write_text(json.dumps(mates, indent=2) + "\n")


def time_all():
    """Measure all variants in one sequential pass without concurrent tournaments."""
    torch.set_num_threads(1)
    rows = np.load("data/shards/test-00000.npy", mmap_mode="r")
    summary = json.loads(BENCHMARK.read_text())
    for tag in TAGS:
        summary[tag]["latency"] = latency(load(checkpoint(tag)), rows)
        print(tag, summary[tag]["latency"], flush=True)
    BENCHMARK.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timing-only", action="store_true")
    args = p.parse_args()
    if args.timing_only:
        time_all()
    else:
        main(args.tags, args.workers)
