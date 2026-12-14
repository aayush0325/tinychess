"""Stockfish targets for v2. Work on training shard 2 only; no held-out decisions."""

from multiprocessing import get_context
from pathlib import Path

import chess.engine
import numpy as np

from .encoding import action, board_from_record
from .engine import open_engine

SHARD = 2
COUNT = 512 * 960
NODES = 6144
SEED = 67


def label(task):
    root, indices, engine_path = task
    records = np.load(root / "shards" / f"train-{SHARD:05}.npy", mmap_mode="r")
    actions = []
    with open_engine(engine_path) as engine:
        limit = chess.engine.Limit(nodes=NODES)
        for idx in indices:
            board = board_from_record(records[idx])
            # One clear per example prevents leakage between unrelated searches.
            move = engine.play(board, limit, game=object()).move
            actions.append(action(move, board.turn))
    return actions


def targets(root: Path, engine_path, workers=14):
    records = np.load(root / "shards" / f"train-{SHARD:05}.npy", mmap_mode="r")
    packed = np.load(root / "packed" / f"train-{SHARD:05}.npy", mmap_mode="r")
    pool = np.flatnonzero((records["ply"] >= 8) & (records["ply"] < 120) & (packed[:, 65] >= 0))
    indices = np.random.default_rng(SEED).choice(pool, COUNT, replace=False)
    tasks = [(root, part, engine_path) for part in np.array_split(indices, workers)]
    with get_context("spawn").Pool(workers) as process_pool:
        actions = np.concatenate(process_pool.map(label, tasks))
    matches = packed[indices, 64:-3] == actions[:, None]
    if not (matches.sum(1) == 1).all():
        raise ValueError("Teacher action not present in legal list")
    slots = matches.argmax(1)
    agreement = float((slots == packed[indices, -3]).mean())
    with open_engine(engine_path) as engine:
        version = engine.id["name"]
    np.savez(
        root / "teacher.npz", indices=indices, slots=slots, version=version, agreement=agreement
    )
    return version, COUNT, agreement
