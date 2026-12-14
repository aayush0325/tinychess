"""V2 measurements: shared holdout, attack and pin probes, lens, ablations, calibration."""

import json

import chess
import torch
from torch.nn import functional as F

from .circuits import trace, twins
from .experiments import TAGS
from .learn import evaluate, forward, read_split
from .model import Config, Policy, legal_scores, load
from .study import ablate, attack_labels, novel_boards, probe


def boards_from_tokens(rows):
    """Decode geometric board state in canonical coordinates, mover is White."""
    codes = (rows[:, :64].int() & 15).cpu().tolist()
    for occupants in codes:
        board = chess.Board.empty()
        for sq, piece in enumerate(occupants):
            if piece in (13, 14):
                piece = 4 if piece == 13 else 10
            if 0 < piece <= 12:
                board.set_piece_at(sq, chess.Piece(1 + (piece - 1) % 6, piece <= 6))
        yield board


def pin_labels(rows):
    """Classify absolute pins among friendly non-king pieces only. Ignore other squares."""
    labels = []
    for board in boards_from_tokens(rows):
        friendly = board.occupied_co[chess.WHITE] & ~board.kings
        labels.extend(
            float(board.is_pinned(chess.WHITE, sq)) if friendly & bit else -1.0
            for sq, bit in enumerate(chess.BB_SQUARES)
        )
    return torch.tensor(labels, device=rows.device)


def calibration(confidence, correct):
    """Ten equal-width reliability bins. The upper endpoint 1 belongs to the last bin."""
    idx = (confidence * 10).long().clamp_max(9)
    bins, ece = [], 0.0
    for k in range(10):
        mask = idx == k
        n = int(mask.sum())
        if n:
            c = confidence[mask].mean().item()
            acc = correct[mask].float().mean().item()
            bins.append({"bin": k, "n": n, "confidence": c, "accuracy": acc})
            ece += n * abs(c - acc) / len(idx)
    return {"ece": ece, "bins": bins}


@torch.inference_mode()
def reliability(model, data):
    outputs = []
    for batch in data.split(512):
        scores, wdl, y, z = forward(model, batch)
        p, q = scores.softmax(-1), wdl.softmax(-1)
        c, i = p.max(1)
        d, j = q.max(1)
        brier = (q - F.one_hot(z, 3).float()).square().sum(1)
        outputs.append(torch.stack([c, i == y, d, j == z, brier], dim=-1))
    c, a, d, b, brier = torch.cat(outputs).T
    return {"move": calibration(c, a), "wdl": calibration(d, b), "brier": brier.mean().item()}


@torch.inference_mode()
def lens(model, rows):
    stats = []
    for batch in rows.split(128):
        policy, _, _, states = model(batch[:, :64], inspect=True)
        legal = batch[:, 64:-3]
        final = legal_scores(policy, legal).argmax(1)
        layers = []
        for state in states:
            logits = legal_scores(model.readout(state)[0], legal)
            pred = logits.argmax(1)
            layers.append(torch.stack((pred == final, pred == batch[:, -3]), dim=1))
        stats.append(torch.stack(layers))
    agree, acc = torch.cat(stats, 1).float().mean(1).T
    return {"agreement_with_final": agree.tolist(), "human_top1": acc.tolist()}


@torch.inference_mode()
def study_v2(root, commit):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    test = read_split(root, "test", 1, "cuda")
    train = read_split(root, "train", 1, "cuda")[:8192].clone()
    novel = test[novel_boards(root, test, 77)]
    sample = novel[:4096]
    pins = pin_labels(train), pin_labels(sample)
    pairs = twins(list(boards_from_tokens(sample)), sample.device)
    output = {
        "test_rows": len(test),
        "novel_rows": len(novel),
        "probe_train": len(train),
        "probe_test": len(sample),
        "pin_positive": int((pins[1] == 1).sum()),
        "pin_eligible": int((pins[1] >= 0).sum()),
        "attack_rate": attack_labels(sample).mean().item(),
        "models": {},
    }
    for tag in ("random", *TAGS):
        if tag == "random":
            model = Policy(Config(False)).cuda().eval()
        else:
            model = load(root / "models" / tag / "policy.pt", "cuda")
        result = {
            "probe_auc": probe(model, train, sample),
            "pin_auc": probe(model, train, sample, labels=pins),
            "twins": trace(model, sample, pairs),
        }
        if tag != "random":
            result.update(
                test=evaluate(model, test),
                novel=evaluate(model, novel),
                calibration=reliability(model, test),
                lens=lens(model, sample),
                head_delta_nll=ablate(model, sample),
            )
            if model.cfg.attacks:
                result["hide_attacks"] = evaluate(model, novel, hide_attacks=True)
        output["models"][tag] = result
        print(tag, result.get("novel"), max(result["pin_auc"]), flush=True)
        (root / "v2-study.json").write_text(json.dumps(output, indent=2) + "\n")
        commit()
    return len(novel)
