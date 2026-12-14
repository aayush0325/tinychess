"""Does attention distinguish two enemy pieces of the same kind?

For each query square with exactly one attacker of the pair, compare that key
to its twin. Select a head on one split, measure attention and remove individual
messages on a separate split. This tests contributions, not internal intent.
"""

import chess
import torch
from torch.nn import functional as F

from .model import legal_scores

KINDS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


def twins(boards, device):
    """Return (true key, foil key, eligible mask) for each board and square."""
    labels = {}
    for kind in KINDS:
        rows = []
        for board in boards:
            keys = list(board.pieces(kind, chess.BLACK))
            if len(keys) != 2:
                rows.append([(0, 0, False)] * 64)
                continue
            a, b = keys
            left, right = board.attacks_mask(a), board.attacks_mask(b)
            rows.append(
                [
                    (a if left & bit else b, b if left & bit else a, bool((left ^ right) & bit))
                    for bit in chess.BB_SQUARES
                ]
            )
        true, foil, eligible = torch.tensor(rows, device=device).unbind(-1)
        labels[chess.piece_name(kind)] = true, foil, eligible.bool()
    return labels


def statistics(maps, labels):
    """Sum over board and query; retain layers and heads."""
    true, foil, mask = labels
    values = []
    for key in (true, foil):
        index = key[:, None, None, :, None].expand(*maps.shape[:-1], 1)
        values.append(maps.gather(-1, index).squeeze(-1))
    a, b = values
    return torch.stack(
        [(x * mask[:, None, None, :]).sum((0, 3)) for x in (a, b, (a > b).float() + 0.5 * (a == b))]
    )


def subset(labels, sl):
    return tuple(x[sl] for x in labels)


def selected_heads(model, rows, labels):
    totals = dict.fromkeys(labels, 0)
    for i in range(0, len(rows), 128):
        sl = slice(i, i + 128)
        maps = model(rows[sl, :64], inspect=True)[2]
        for name, keys in labels.items():
            totals[name] = totals[name] + statistics(maps, subset(keys, sl))
    chosen = {}
    for name, (a, b, _) in totals.items():
        index = int((a - b).argmax())
        chosen[name] = divmod(index, model.cfg.heads)
    return chosen


def remove_messages(model, tokens, layer, head, weights, key, mask):
    """Subtract α_ij v_j at every eligible query, leaving all other weights fixed."""
    block = model.blocks[layer]
    width = model.cfg.width // model.cfg.heads
    channels = slice(head * width, (head + 1) * width)
    alpha = weights.gather(2, key[..., None]) * mask[..., None]
    values = None

    def capture(module, args, qkv):
        nonlocal values
        values = qkv.chunk(3, dim=-1)[2][..., channels]

    def intervene(module, args):
        update = args[0].clone()
        update[..., channels] -= alpha * values.gather(1, key[..., None].expand(-1, -1, width))
        return (update,)

    hook = block.qkv.register_forward_hook(capture)
    edit = block.mix.register_forward_pre_hook(intervene)
    try:
        return model(tokens, inspect=True)[0]
    finally:
        hook.remove()
        edit.remove()


@torch.inference_mode()
def trace(model, sample, pairs):
    n = len(sample) // 2
    if not n or n % 128 or len(sample) != n * 2:
        raise ValueError("Expected equal splits of full batches")
    chosen = selected_heads(model, sample[:n], pairs)
    result = {}
    for name, (layer, head) in chosen.items():
        totals = 0
        diffs = []
        for i in range(n, 2 * n, 128):
            sl = slice(i, i + 128)
            true, foil, mask = subset(pairs[name], sl)
            x, legal, y = sample[sl, :64], sample[sl, 64:-3], sample[sl, -3].long()
            policy, _, maps, _ = model(x, inspect=True)
            weights = maps[:, layer, head]
            totals = totals + statistics(weights[:, None, None], (true, foil, mask)).flatten()
            base = F.cross_entropy(legal_scores(policy, legal), y, reduction="none")
            changes = []
            for key in (true, foil):
                edited = remove_messages(model, x, layer, head, weights, key, mask)
                change = F.cross_entropy(legal_scores(edited, legal), y, reduction="none") - base
                changes.append(change[mask.any(1)])
            diffs.append(torch.stack(changes, 1))
        count = int(pairs[name][2][n:].sum())
        a, b, wins = (totals / count).tolist()
        differences = torch.cat(diffs)
        real, control = differences.mean(0).tolist()
        result[name] = {
            "layer": layer + 1,
            "head": head + 1,
            "query_pairs": count,
            "eligible_boards": len(differences),
            "attacker_attention": a,
            "foil_attention": b,
            "pair_accuracy": wins,
            "remove_attacker_delta_nll": real,
            "remove_foil_delta_nll": control,
        }
    return result
