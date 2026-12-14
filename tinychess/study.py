"""Novel-board evaluation, frozen-state probes and causal head interventions."""

import json
from pathlib import Path

import numpy as np
import torch

from .learn import evaluate, read_split
from .model import Config, Policy, load


def novel_boards(root, test, shards):
    """Reject test boards whose canonical 64 occupants occurred in the training pool.

    Use a random 64-bit linear fingerprint. Attack flags are derived, and the
    occupant codes already include castling and en-passant rights.
    """
    rng = torch.Generator(device=test.device).manual_seed(142)
    coeff = torch.randint(0, 2**63 - 1, (64,), generator=rng, device=test.device)

    def fingerprint(batch):
        return ((batch[:, :64].long() & 15) * coeff).sum(1)

    keys, inverse = fingerprint(test).unique(sorted=True, return_inverse=True)
    hits = torch.zeros_like(keys, dtype=torch.bool)
    for i in range(shards):
        data = np.load(root / "packed" / f"train-{i:05}.npy", mmap_mode="c")
        for rows in torch.from_numpy(data).split(100000):
            codes = fingerprint(rows.to(test.device))
            idx = torch.searchsorted(keys, codes).clamp_max(len(keys) - 1)
            hits[idx[codes == keys[idx]]] = True
    return ~hits[inverse]


def attack_labels(rows):
    # Bit 10–15: the opponent's six geometric attack types.
    return ((rows[:, :64].int() & 0xFC00) != 0).flatten().float()


def auc(scores, y):
    """Mann–Whitney statistic with half credit for tied probe scores."""
    y = y.bool()
    negatives = scores[~y].sort().values
    pos = scores[y]
    lo = torch.searchsorted(negatives, pos)
    hi = torch.searchsorted(negatives, pos, right=True)
    return ((lo + hi).double().mean() / (2 * len(negatives))).item()


def design_matrix(model, rows):
    *_, states = model(rows[:, :64], inspect=True)
    stacked = torch.stack(states).flatten(1, 2)
    return torch.cat((stacked, torch.ones_like(stacked[..., :1])), dim=-1)


@torch.inference_mode()
def probe(model, train, test, *, labels=None):
    """Shared-across-squares linear map per layer; no updates to the transformer."""
    d = model.cfg.width + 1
    shape = (model.cfg.layers + 1, d)
    gram = torch.zeros(*shape, d, device=train.device, dtype=torch.double)
    xy = torch.zeros(*shape, device=train.device, dtype=torch.double)
    if labels is None:
        labels = (attack_labels(train), attack_labels(test))
    train_y, test_y = labels
    for part, y in zip(train.split(128), train_y.split(128 * 64), strict=True):
        x = design_matrix(model, part)
        keep = y >= 0
        x, y = x[:, keep], y[keep]
        gram += x.mT @ x
        xy += x.mT @ y
    ridge = torch.eye(d, device=train.device, dtype=torch.double)
    ridge[-1, -1] = 0  # intercept
    weights = torch.linalg.solve(gram + 10 * ridge, xy.unsqueeze(-1)).float()
    scores = torch.cat([(design_matrix(model, b) @ weights).squeeze(-1) for b in test.split(128)], 1)
    keep = test_y >= 0
    return [auc(layer[keep], test_y[keep]) for layer in scores]


@torch.inference_mode()
def ablate(model, test):
    """Remove one head's contribution immediately before its block's output projection."""
    base = evaluate(model, test)["policy_nll"]
    changes = []
    width = model.cfg.width // model.cfg.heads
    for block in model.blocks:
        deltas = []
        for h in range(model.cfg.heads):

            def remove(module, inputs, h=h):
                x = inputs[0].clone()
                x[..., h * width : (h + 1) * width] = 0
                return (x,)

            handle = block.mix.register_forward_pre_hook(remove)
            try:
                deltas.append(evaluate(model, test)["policy_nll"] - base)
            finally:
                handle.remove()
        changes.append(deltas)
    return changes


@torch.inference_mode()
def study(root: Path, shards=40):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    test = read_split(root, "test", 1, "cuda")
    train = read_split(root, "train", 1, "cuda")[:8192].clone()
    novel = test[novel_boards(root, test, shards)]
    sample = novel[:4096]
    result = {
        "test_rows": len(test),
        "novel_rows": len(novel),
        "probe_train": len(train),
        "probe_test": len(sample),
        "probe_positive": attack_labels(sample).mean().item(),
        "models": {},
    }
    random = Policy(Config(False)).cuda().eval()
    result["random_probe_auc"] = probe(random, train, sample)
    for tag in ("pieces", "attacks", "rl"):
        model = load(root / "models" / tag / "policy.pt", "cuda")
        record = {
            "test": evaluate(model, test),
            "novel": evaluate(model, novel),
            "probe_auc": probe(model, train, sample),
            "head_delta_nll": ablate(model, sample),
        }
        if model.cfg.attacks:
            record["hide_attacks"] = evaluate(model, novel, hide_attacks=True)
        result["models"][tag] = record
        print(tag, record["novel"], record["probe_auc"], flush=True)
    (root / "study.json").write_text(json.dumps(result, indent=2) + "\n")
    return len(novel)
