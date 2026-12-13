"""On-policy, one-move contextual bandit using Stockfish as a training critic."""

import json
import math
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from .encoding import action, board_from_record
from .learn import evaluate, read_split
from .model import legal_scores, load, save


def advantages(rewards):
    """Baseline for each sample = mean reward of the *other* samples at its board."""
    n = rewards.shape[1]
    if n < 2:
        raise ValueError("The leave-one-out baseline needs at least two samples")
    return (rewards - rewards.mean(1, keepdim=True)) * (n / (n - 1))


def distribution(model, batch):
    logits, _ = model(batch[:, :64])
    legal = batch[:, 64:-3]
    # Use finite padding here so KL terms are 0 rather than 0 * (-inf - -inf).
    return legal_scores(logits, legal).masked_fill(legal < 0, -1e9).log_softmax(1)


def _init_worker(path):
    from multiprocessing.util import Finalize

    import chess.engine

    global _engine
    _engine = chess.engine.SimpleEngine.popen_uci(path)
    _engine.configure({"Threads": 1, "Hash": 8})
    Finalize(None, _engine.quit, exitpriority=10)


def _reward(task):
    import chess.engine

    record, ids, nodes = task
    board = board_from_record(record)
    side = board.turn
    moves = {action(move, side): move for move in board.legal_moves}
    result = {}
    for idx in dict.fromkeys(ids):
        board.push(moves[idx])
        outcome = board.outcome()
        if outcome:
            result[idx] = 0 if outcome.winner is None else (1 if outcome.winner == side else -1)
        else:
            analysis = _engine.analyse(board, chess.engine.Limit(nodes=nodes))
            cp = analysis["score"].pov(side).score(mate_score=100000)
            result[idx] = math.tanh(cp / 350)
        board.pop()
    return [result[i] for i in ids]


def reinforce(
    root: Path,
    source: str,
    engine: str,
    steps: int,
    deadline: float,
    commit,
    batch_size=192,
    nodes=2048,
    workers=10,
    seed=43,
):
    from .engine import open_engine

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    reference = load(root / "models" / source / "policy.pt", "cuda").requires_grad_(False)
    model = load(root / "models" / source / "policy.pt", "cuda").train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.000025, weight_decay=0)
    with open_engine(engine) as sf:
        version = sf.id["name"]
    out = root / "models" / "rl"
    train = read_split(root, "train", 1, "cuda")
    val = read_split(root, "val", 1, "cuda")
    records = np.load(root / "shards" / "train-00000.npy", mmap_mode="r")
    candidates = np.flatnonzero((records["ply"] >= 12) & (records["ply"] < 100))
    indices = np.random.default_rng(seed).choice(candidates, (steps, batch_size), replace=False)
    info = {
        "source": source,
        "seed": seed,
        "batch": batch_size,
        "samples": 4,
        "nodes": nodes,
        "engine": version,
        "steps": steps,
        "history": [],
    }
    print(info, flush=True)
    window = []
    start = time.monotonic()
    # Workers run a CPU engine apiece. Never fork a live CUDA context.
    pool = get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(engine,))
    try:
        for step, idx in enumerate(indices, 1):
            batch = train[torch.as_tensor(idx, device="cuda")]
            with torch.no_grad():
                anchor = distribution(reference, batch)
            logp = distribution(model, batch)
            sampled = torch.multinomial(logp.detach().exp(), 4, replacement=True)
            ids = batch[:, 64:-3].gather(1, sampled).tolist()
            tasks = [(record, choices, nodes) for record, choices in zip(records[idx], ids)]
            rewards = torch.tensor(
                pool.map(_reward, tasks, chunksize=2), device="cuda", dtype=torch.float
            )
            gain = (advantages(rewards) * logp.gather(1, sampled)).mean()
            kl = (logp.exp() * (logp - anchor)).sum(1).mean()
            loss = -gain + 0.12 * kl
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite policy gradient")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            window.append([rewards.mean().item(), kl.item(), rewards.std(1).mean().item()])
            stopping = time.time() > deadline
            if step == 1 or step % 64 == 0 or step == steps or stopping:
                r, k, std = np.mean(window, axis=0).tolist()
                report = dict(
                    step=step,
                    mean_reward=r,
                    kl=k,
                    group_std=std,
                    seconds=time.monotonic() - start,
                    **evaluate(model, val),
                )
                window.clear()
                info["history"].append(report)
                print(json.dumps(report), flush=True)
                save(out / "policy.pt", model, info)
                (out / "history.json").write_text(json.dumps(info, indent=2) + "\n")
                commit()
            if stopping:
                break
    finally:
        pool.close()
        pool.join()
    return info["history"][-1]
