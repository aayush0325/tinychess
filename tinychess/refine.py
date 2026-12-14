"""Hard-label engine distillation followed by conservative, sampled one-move RL."""

import json
import time
from multiprocessing import get_context

import numpy as np
import torch
from torch.nn import functional as F

from .engine import open_engine
from .experiments import SCALE
from .learn import evaluate, read_split
from .model import load, save
from .rl import _init_worker, _reward, advantages, distribution
from .teacher import COUNT, NODES, SHARD


def best_supervised(root):
    def loss(tag):
        run = json.loads((root / "models" / tag / "history.json").read_text())
        if run["history"][-1]["step"] != run["steps"]:
            raise ValueError(f"Finish {tag} before selecting a parent")
        return min(row["policy_nll"] for row in run["history"])

    return min(SCALE, key=loss)


def models(root, parent, lr):
    path = root / "models" / parent / "policy.pt"
    reference = load(path, "cuda").requires_grad_(False)
    model = load(path, "cuda").train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    return reference, model, opt


def update(model, opt, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Invalid fine-tuning loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


def kl_to_reference(logp, anchor):
    return (logp.exp() * (logp - anchor)).sum(1).mean()


def record(root, model, info, report, commit, *, best=True):
    info["history"].append(report)
    folder = root / "models" / info["tag"]
    if best:
        info["best_step"] = report["step"]
        save(folder / "policy.pt", model, info)
    (folder / "history.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info["tag"], report, flush=True)
    commit()


def teacher_data(root):
    with np.load(root / "teacher.npz") as targets:
        x = read_split(root, "train", 1, "cuda", start=SHARD)
        x = x[torch.as_tensor(targets["indices"], device="cuda")]
        y = torch.as_tensor(targets["slots"], device="cuda").long()
        return x, y, str(targets["version"]), float(targets["agreement"])


@torch.inference_mode()
def teacher_eval(model, held, labels):
    p = torch.cat([distribution(model, batch) for batch in held.split(512)])
    return {
        "teacher_nll": F.nll_loss(p, labels).item(),
        "teacher_top1": (p.argmax(1) == labels).float().mean().item(),
    }


def distill(root, deadline, commit, *, limit=1507):
    torch.set_num_threads(2)
    torch.manual_seed(68)
    parent = best_supervised(root)
    lr = 0.00008
    ref, model, opt = models(root, parent, lr)
    val = read_split(root, "val", 1, "cuda")
    x, y, version, agreement = teacher_data(root)
    n, size = COUNT - 20480, 512
    steps = 2 * (n // size)
    if not 1 <= limit <= steps:
        raise ValueError("Choose at most two passes of teacher labels")
    info = {
        "tag": "distill",
        "parent": parent,
        "batch": size,
        "steps": steps,
        "seed": 68,
        "lr": lr,
        "train_labels": n,
        "dev_labels": COUNT - n,
        "nodes": NODES,
        "engine": version,
        "human_teacher_agreement": agreement,
        "history": [],
        "initial": teacher_eval(ref, x[n:], y[n:]),
    }
    order = torch.cat([torch.randperm(n, device="cuda") for _ in range(2)])
    best = float("inf")
    start = time.monotonic()
    for step, indices in enumerate(order.split(size), 1):
        batch = x[indices]
        logp = distribution(model, batch)
        cost = 0.7 * F.nll_loss(logp, y[indices]) + 0.3 * F.nll_loss(logp, batch[:, -3].long())
        kl = kl_to_reference(logp, distribution(ref, batch))
        update(model, opt, cost + 0.2 * kl)
        stop = step == limit or time.time() > deadline
        if step % 230 == 0 or step == steps or stop:
            report = {
                "step": step,
                "seconds": time.monotonic() - start,
                "kl": kl.item(),
                **teacher_eval(model, x[n:], y[n:]),
                **evaluate(model, val),
            }
            score = report["teacher_nll"]
            record(root, model, info, report, commit, best=score < best)
            best = min(score, best)
        if stop:
            break
    return info["best_step"], info["history"][-1]


def reinforce(root, path, deadline, commit, *, workers=10):
    torch.set_num_threads(2)
    seed, lr, steps, size, nodes = 69, 0.000015, 1024, 192, 4096
    torch.manual_seed(seed)
    ref, model, opt = models(root, "distill", lr)
    val = read_split(root, "val", 1, "cuda")
    x, y, _, _ = teacher_data(root)
    data = read_split(root, "train", 1, "cuda", start=3)
    records = np.load(root / "shards/train-00003.npy", mmap_mode="r")
    possible = np.flatnonzero((records["ply"] >= 12) & (records["ply"] < 100))
    order = np.random.default_rng(seed).choice(possible, (steps, size), replace=False)
    with open_engine(path) as sf:
        version = sf.id["name"]
    info = {
        "tag": "rl2",
        "parent": "distill",
        "seed": seed,
        "batch": size,
        "steps": steps,
        "lr": lr,
        "samples": 4,
        "engine": version,
        "nodes": nodes,
        "history": [],
    }
    start = time.monotonic()
    window = []
    with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(path,)) as pool:
        for step, ids in enumerate(order, 1):
            batch = data[torch.as_tensor(ids, device="cuda")]
            logp = distribution(model, batch)
            sampled = torch.multinomial(logp.detach().exp(), 4, replacement=True)
            moves = batch[:, 64:-3].gather(1, sampled).tolist()
            tasks = [(r, actions, nodes) for r, actions in zip(records[ids], moves)]
            pending = pool.map_async(_reward, tasks, chunksize=2)
            kl = kl_to_reference(logp, distribution(ref, batch))
            # Never replay the last 20,480 teacher labels used for checkpoint selection.
            replay = torch.randint(COUNT - 20480, (size,), device="cuda")
            imitation = F.nll_loss(distribution(model, x[replay]), y[replay])
            rewards = torch.tensor(pending.get(), dtype=torch.float, device="cuda")
            gain = (advantages(rewards) * logp.gather(1, sampled)).mean()
            update(model, opt, -gain + 0.24 * kl + 0.08 * imitation)
            window.append([rewards.mean().item(), kl.item()])
            stop = time.time() > deadline
            if step % 128 == 0 or step == steps or stop:
                r, k = np.mean(window, axis=0).tolist()
                report = {
                    "step": step,
                    "seconds": time.monotonic() - start,
                    "kl": k,
                    "mean_reward": r,
                    **teacher_eval(model, x[-20480:], y[-20480:]),
                    **evaluate(model, val),
                }
                # Fixed endpoint, not selected for favorable engine noise.
                record(root, model, info, report, commit)
                window.clear()
            if stop:
                break
    return info["best_step"], info["history"][-1]
