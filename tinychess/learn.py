"""Supervised Modal training and device-independent held-out metrics."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .encoding import ROW_SIZE
from .model import Config, Policy, legal_scores, load, save


def read_split(root: Path, split: str, shards: int, device: str, *, start=0):
    files = [root / "packed" / f"{split}-{i:05}.npy" for i in range(start, start + shards)]
    arrays = [np.load(f, mmap_mode="c") for f in files]
    data = torch.empty((sum(map(len, arrays)), ROW_SIZE), dtype=torch.int16, device=device)
    i = 0
    for arr in arrays:
        data[i : i + len(arr)].copy_(torch.from_numpy(arr))
        i += len(arr)
    return data


def forward(model, batch, hide_attacks=False):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda):
        raw, outcome = model(batch[:, :64], hide_attacks=hide_attacks)
    logits = legal_scores(raw, batch[:, 64:-3])
    return logits, outcome.float(), batch[:, -3].long(), batch[:, -2].long()


@torch.inference_mode()
def evaluate(model, data, *, hide_attacks=False, batch_size=512):
    """Human move and actual outcome prediction; no engine labels are involved."""
    metrics = []
    for batch in data.split(batch_size):
        scores, wdl, y, z = forward(model, batch, hide_attacks)
        correct = scores.topk(3).indices == y[:, None]
        legal_count = (batch[:, 64:-3] >= 0).sum(-1)
        metrics.append(
            torch.stack(
                [
                    correct[:, 0].float(),
                    correct.any(1).float(),
                    1 / legal_count,
                    F.cross_entropy(scores, y, reduction="none"),
                    (wdl.argmax(-1) == z).float(),
                    F.cross_entropy(wdl, z, reduction="none"),
                ],
                dim=-1,
            )
        )
    names = ("top1", "top3", "random_top1", "policy_nll", "wdl_top1", "wdl_nll")
    return dict(zip(names, torch.cat(metrics).mean(0).tolist()))


def train(
    root: Path,
    attacks: bool,
    shards: int,
    steps: int,
    batch_size: int,
    seed: int,
    deadline: float,
    commit,
    *,
    tag=None,
    config=None,
    parent=None,
    start_shard=0,
    peak_lr=0.0015,
):
    """One pass. A continuation starts a fresh optimizer on disjoint shard indices."""
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    tag = tag or ("attacks" if attacks else "pieces")
    out = root / "models" / tag
    train_data = read_split(root, "train", shards, "cuda", start=start_shard)
    val = read_split(root, "val", 1, "cuda")
    if steps * batch_size > len(train_data):
        raise ValueError("Not enough rows for a single pass")
    order = torch.randperm(len(train_data), device="cuda", dtype=torch.int32)
    if parent:
        model = load(root / "models" / parent / "policy.pt", "cuda").train()
        if model.cfg != Config(attacks):
            raise ValueError("Unexpected parent configuration")
    else:
        model = Policy(config or Config(attacks)).cuda()
    opt = torch.optim.AdamW(
        model.parameters(), lr=peak_lr, betas=(0.9, 0.98), weight_decay=0.05, fused=True
    )
    info = {
        "tag": tag,
        "seed": seed,
        "shards": shards,
        "start_shard": start_shard,
        "parent": parent,
        "peak_lr": peak_lr,
        "steps": steps,
        "batch": batch_size,
        "params": sum(p.numel() for p in model.parameters()),
        "gpu": torch.cuda.get_device_name(),
        "history": [],
    }
    print(tag, info, flush=True)
    batch = torch.empty((batch_size, ROW_SIZE), dtype=torch.int16, device="cuda")

    def backward():
        opt.zero_grad(set_to_none=True)
        scores, wdl, y, z = forward(model, batch)
        loss = F.cross_entropy(scores, y) + 0.25 * F.cross_entropy(wdl, z)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        return loss.detach()

    # Capture the fixed-shape forward/backward only. LR changes on every update.
    graph = torch.cuda.CUDAGraph()
    start = time.monotonic()
    best = math.inf
    if parent:
        info["initial_validation"] = evaluate(model, val)
    warmup = min(1000, max(1, steps // 10))
    interval = max(1, steps // 10)
    for i in range(1, steps + 1):
        idx = order[(i - 1) * batch_size : i * batch_size]
        torch.index_select(train_data, 0, idx, out=batch)
        if i <= 10:
            loss = backward()
        else:
            if i == 11:
                with torch.cuda.graph(graph):
                    loss = backward()
            graph.replay()
        progress = max(0, i - warmup) / max(1, steps - warmup)
        lr = peak_lr * min(1, i / warmup) * (0.55 + 0.45 * math.cos(math.pi * progress))
        opt.param_groups[0]["lr"] = lr
        opt.step()
        if i in (1, 20, 200) or i % 500 == 0:
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Loss at step {i}: {value}")
            print(
                f"{tag} {i}/{steps} loss={value:.4f} {i * batch_size / (time.monotonic() - start):,.0f} rows/s",
                flush=True,
            )
        stopping = time.time() > deadline
        if i % interval == 0 or i == steps or stopping or i == 1000:
            report = dict(step=i, lr=lr, seconds=time.monotonic() - start, **evaluate(model, val))
            info["history"].append(report)
            print(tag, json.dumps(report), flush=True)
            if report["policy_nll"] < best:
                best = report["policy_nll"]
                info["best_step"] = i
                save(out / "policy.pt", model, info)
            (out / "history.json").write_text(json.dumps(info, indent=2) + "\n")
            commit()
        if stopping:
            break
    return info
