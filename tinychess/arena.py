"""Color-reversed Stockfish matches, PGNs and opening-clustered performance ratings."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

from .engine import open_engine, stockfish_path
from .model import load
from .play import predict

# Six book plies. Each model gets both colors of each opening against each level.
OPENINGS = (
    "e4 e5 Nf3 Nc6 Bb5 a6",
    "d4 d5 c4 e6 Nc3 Nf6",
    "e4 c5 Nf3 d6 d4 cxd4",
    "c4 e5 Nc3 Nf6 g3 d5",
    "d4 Nf6 c4 g6 Nc3 Bg7",
    "e4 c6 d4 d5 Nc3 dxe4",
    "e4 e6 d4 d5 Nd2 Nf6",
    "Nf3 d5 g3 Nf6 Bg2 e6",
    "e4 e5 Nf3 Nc6 Bc4 Bc5",
    "d4 Nf6 c4 e6 Nc3 Bb4",
    "e4 c5 c3 Nf6 e5 Nd5",
    "d4 d5 c4 c6 Nf3 Nf6",
    "e4 d6 d4 Nf6 Nc3 g6",
    "c4 c5 Nf3 Nc6 Nc3 Nf6",
    "d4 Nf6 Nf3 d5 Bf4 e6",
    "e4 e5 Nf3 Nf6 Nxe5 d6",
    "d4 Nf6 c4 g6 Nc3 d5",
    "e4 e6 d4 d5 e5 c5",
    "e4 c5 Nf3 Nc6 Bb5 g6",
    "d4 f5 g3 Nf6 Bg2 g6",
    "e4 e5 Nf3 Nc6 d4 exd4",
    "d4 d5 c4 dxc4 Nf3 Nf6",
    "e4 c6 d4 d5 e5 Bf5",
    "Nf3 Nf6 c4 e6 g3 d5",
    "e4 c5 Nf3 e6 d4 cxd4",
    "d4 Nf6 c4 e6 Nf3 b6",
    "e4 d5 exd5 Qxd5 Nc3 Qa5",
    "c4 Nf6 Nc3 g6 e4 d6",
    "e4 e5 Nc3 Nc6 Bc4 Nf6",
    "d4 Nf6 c4 c5 d5 e6",
    "e4 c5 Nc3 Nc6 g3 g6",
    "d4 d5 Nf3 Nf6 e3 e6",
)

# A second panel, locked before the v2 leader is known. Do not use for selection.
HOLDOUT = (
    "e4 e5 Nf3 Nc6 Bb5 Nf6",
    "d4 Nf6 c4 e6 g3 d5",
    "e4 c5 Nf3 Nc6 d4 cxd4",
    "d4 d5 c4 c6 Nc3 dxc4",
    "e4 e6 d4 d5 Nc3 Bb4",
    "c4 e5 g3 Nf6 Bg2 d5",
    "d4 Nf6 c4 c5 d5 b5",
    "e4 c6 d4 d5 e5 c5",
    "e4 e5 Bc4 Nf6 d3 c6",
    "Nf3 Nf6 g3 g6 Bg2 Bg7",
    "e4 d5 exd5 Nf6 d4 Nxd5",
    "d4 d5 c4 dxc4 e4 e5",
    "e4 e6 d4 d5 exd5 exd5",
    "d4 Nf6 c4 g6 g3 Bg7",
    "c4 c5 Nf3 Nf6 g3 b6",
    "e4 c5 Nc3 Nc6 f4 g6",
    "e4 e5 f4 exf4 Nf3 g5",
    "Nf3 d5 c4 d4 b4 f6",
    "d4 Nf6 c4 e6 Nf3 Bb4+",
    "e4 d6 d4 Nf6 Nc3 e5",
    "e4 c5 Nf3 e6 c3 d5",
    "d4 d5 Nf3 Nf6 Bf4 c5",
    "e4 e5 Nf3 d6 d4 exd4",
    "d4 f5 g3 Nf6 Bg2 e6",
    "c4 Nf6 Nc3 e5 g3 Bb4",
    "e4 Nf6 e5 Nd5 d4 d6",
    "d4 Nf6 Bg5 Ne4 Bf4 d5",
    "e4 c6 d4 d5 exd5 cxd5",
    "Nf3 c5 g3 Nc6 Bg2 e5",
    "d4 d5 Nc3 Nf6 Bg5 Nbd7",
    "e4 c5 d4 cxd4 c3 dxc3",
    "c4 e6 Nc3 d5 d4 Be7",
)


def fit_ratings(levels, points):
    """Solve sum(expected score) = sum(observed points), vectorized over samples."""
    levels = np.asarray(levels, dtype=float)
    points = np.asarray(points, dtype=float)
    lo, hi = np.full_like(points, -6000), np.full_like(points, 9000)
    unique, counts = np.unique(levels, return_counts=True)
    for _ in range(32):
        x = (lo + hi) / 2
        expected = sum(n / (1 + 10 ** ((r - x) / 400)) for r, n in zip(unique, counts))
        lo = np.where(expected < points, x, lo)
        hi = np.where(expected < points, hi, x)
    return np.where(points == 0, -np.inf, np.where(points == len(levels), np.inf, (lo + hi) / 2))


def summary(records):
    """Keep both colors and all levels together when resampling an opening."""
    by_level = {}
    clusters = {}
    for game in records:
        level, score = game["elo"], game["score"]
        counts = by_level.setdefault(level, {"wins": 0, "draws": 0, "losses": 0, "unfinished": 0})
        counts[{0: "losses", 0.5: "draws", 1: "wins", None: "unfinished"}[score]] += 1
        clusters.setdefault(game["opening"], []).append(game)
    result = {
        "games": len(records),
        "results": by_level,
        "pairs": len(clusters),
        "performance_elo": None,
        "bootstrap_95": None,
    }
    # Do not silently score truncated games as draws or omit them from an estimate.
    if any(game["score"] is None for game in records):
        return result
    levels = [game["elo"] for game in records]
    totals = np.array([sum(g["score"] for g in games) for games in clusters.values()])
    samples = np.random.default_rng(42).choice(totals, (10000, len(totals)), replace=True)
    estimates = fit_ratings(levels, samples.sum(1))
    rating = float(fit_ratings(levels, totals.sum()))
    if np.isfinite(rating):
        result["performance_elo"] = round(rating)
        if len(totals) > 1:
            bounds = np.quantile(estimates, [0.025, 0.975], method="inverted_cdf")
            result["bootstrap_95"] = [round(b) if np.isfinite(b) else None for b in bounds]
    return result


def game_result(board):
    end = board.outcome()
    if end:
        return end.result(), end.termination.name.lower()
    if board.is_repetition(3):
        return "1/2-1/2", "threefold"
    if board.is_fifty_moves():
        return "1/2-1/2", "fifty_moves"
    return None


def play_game(model, tag, engine, level, nodes, opening, white, book):
    board = chess.Board()
    for san in book[opening].split():
        board.push_san(san)
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": level})
    game_id = object()  # sends ucinewgame and clears hash between games
    while not (end := game_result(board)) and board.ply() < 400:
        if board.turn == white:
            ranked, _ = predict(model, board)
            move = ranked[0][0]
        else:
            move = engine.play(board, chess.engine.Limit(nodes=nodes), game=game_id).move
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move {move} at {board.fen()}")
        board.push(move)
    result, reason = end or ("*", "ply_limit")
    score = {"1-0": int(white), "0-1": int(not white), "1/2-1/2": 0.5, "*": None}[result]
    bot = f"TinyChess {tag}"
    fish = f"{engine.id['name']} ({level})"
    game = chess.pgn.Game.from_board(board)
    game.headers.update(
        Event="TinyChess paired evaluation",
        Result=result,
        White=bot if white else fish,
        Black=fish if white else bot,
        Termination=reason,
        Nodes=str(nodes),
        Book=book[opening],
    )
    return {
        "opening": opening,
        "elo": level,
        "model_white": white,
        "score": score,
        "plies": board.ply(),
        "reason": reason,
        "pgn": str(game),
    }


def _worker(job):
    checkpoint, tag, path, tasks, nodes, book = job
    torch.set_num_threads(1)
    model = load(checkpoint)
    with open_engine(path) as engine:
        return [play_game(model, tag, engine, elo, nodes, op, white, book) for op, elo, white in tasks]


def tournament(checkpoint, out, engine, levels, nodes, pairs, workers, holdout=False):
    book = HOLDOUT if holdout else OPENINGS
    if holdout and out.resolve() == Path("results/arena").resolve():
        out = Path("results/confirmation")
    if not 1 <= pairs <= len(book) or min(workers, nodes) < 1:
        raise ValueError("Choose 1–32 opening pairs and positive nodes and workers")
    path = stockfish_path(engine)
    with open_engine(path) as sf:
        opt = sf.options["UCI_Elo"]
        if not all(opt.min <= x <= opt.max for x in levels):
            raise ValueError(f"Engine supports {opt.min} to {opt.max}")
        version = sf.id["name"]
    tag = checkpoint.parent.name
    tasks = [(op, level, white) for op in range(pairs) for level in levels for white in (True, False)]
    jobs = [(checkpoint, tag, path, tasks[i::workers], nodes, book) for i in range(min(workers, len(tasks)))]
    with get_context("spawn").Pool(len(jobs)) as pool:
        games = [g for group in pool.map(_worker, jobs) for g in group]
    games.sort(key=lambda g: (g["elo"], g["opening"], not g["model_white"]))
    report = dict(model=tag, engine=version, nodes=nodes, **summary(games))
    if holdout:
        report["panel"] = "confirmation"
    print(json.dumps(report, indent=2))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.pgn").write_text("".join(g.pop("pgn") + "\n\n" for g in games))
    report["records"] = games
    (out / f"{tag}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("models/attacks/policy.pt"))
    p.add_argument("--out", type=Path, default=Path("results/arena"))
    p.add_argument("--engine")
    p.add_argument("--levels", type=int, nargs="+", default=[1320, 1600, 1900])
    p.add_argument("--nodes", type=int, default=10000)
    p.add_argument("--pairs", type=int, default=32)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--holdout", action="store_true", help="Use the separate confirmation openings")
    tournament(**vars(p.parse_args()))
