"""Refresh the published result blocks from the same ranking used by the demo."""

import json
import re
from pathlib import Path

import chess
import torch

from tinychess.experiments import NAMES, checkpoint, leaderboard
from tinychess.model import load
from tinychess.play import predict

HUB = "https://huggingface.co/aayush0325/tinychess-1m"
SITE = "https://tinychess-1m.vercel.app/"


def update(path, sections):
    text = path.read_text()
    for key, content in sections.items():
        pattern = rf"<!-- {key} -->.*?<!-- /{key} -->"
        value = f"<!-- {key} -->\n{content.strip()}\n<!-- /{key} -->"
        text, count = re.subn(pattern, lambda _, v=value: v, text, flags=re.DOTALL)
        if count != 1:
            raise ValueError(f"Expected exactly one '{key}' section in {path}")
    path.write_text(text)


def interval(record):
    lo, hi = record["bootstrap_95"]
    return f"{record['delta']:+.1f} [{lo:+.1f}, {hi:+.1f}]".replace("-", "−")


def results(rows, hub):
    table = [
        "| Checkpoint | Human top 1 | Novel top 1 | Puzzle lines | W–D–L | Elo fit (95%) | CPU p50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(rows):
        tag = r["tag"]
        if hub:
            url = f"{HUB}/resolve/main/" + ("" if i == 0 else f"{tag}/") + "model.safetensors"
        else:
            url = f"models/{tag}/"
        lo, hi = r["interval"]
        table.append(
            f"| [{r['name']}]({url}) | {r['top1']:.2%} | {r['novel']:.2%} | {r['puzzles']:.2%} | "
            f"{r['wins']}–{r['draws']}–{r['losses']} | {r['elo']:,} ({lo:,}–{hi:,}) | {r['p50_ms']:.2f} ms |"
        )
    return "\n".join(table)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    rows = leaderboard()
    first = rows[0]
    tag = first["tag"]
    study = json.loads(Path("results/v2-study.json").read_text())
    pairing = json.loads(Path("results/arena/paired.json").read_text())
    confirmation = json.loads(Path("results/confirmation/paired.json").read_text())
    cost = sum(float(r["cost"]) for r in json.loads(Path("results/modal-costs.json").read_text()))
    data = study["models"]["pieces77"]
    knight = data["twins"]["knight"]
    second = rows[1]
    if (tag, second["tag"]) != ("medium", "rl2") or first["points"] != second["points"]:
        raise ValueError("Update the v2 tie interpretation for the new tournament.")
    lead = f"""**[Medium]({SITE}) and [RL v2]({SITE}?model=rl2) tied for first** at
{first["points"]:g}/192 points each, or **{first["elo"]:,} performance Elo** against
three Stockfish settings. This is a fixed-engine benchmark, not a human rating.
The fixed experiment order breaks ties, making Medium the default. Its
{first["params"]:,} parameters matched **{first["top1"]:.2%}** of human moves in
one forward pass. RL v2 solved the most puzzle lines: **{second["puzzles"] * 4096:,.0f}/4,096**.

Compared with the v1 leader, Medium's paired difference was **{interval(pairing[tag + "_minus_rl"])} Elo**.
On 32 additional openings excluded from selection it was
**{interval(confirmation[tag + "_minus_rl"])} Elo**. Brackets are 95% opening-bootstrap
intervals. The new games leave the direction of the difference unresolved."""
    summary = f"""Human accuracy uses 50,000 game-disjoint test positions. Novel excludes
boards seen in **any** of the 77 training shards, leaving {study["novel_rows"]:,} rows.
Puzzle accuracy requires the complete recorded line on 4,096 Lichess puzzles,
accepting alternative immediate mates. CPU medians include encoding, legal
filtering and ranking on one Ryzen 7 7435HS thread, 500 calls after 20 warmups.

The 77M pieces-only network reached **{data["probe_auc"][4]:.4f} AUROC** for
opponent attacks at layer four without attack features. Its layer {knight["layer"]},
head {knight["head"]} put more attention on the attacking knight than the other
enemy knight in **{knight["pair_accuracy"]:.1%}** of {knight["query_pairs"]:,} eligible
query pairs (ties count half). We selected the head and evaluated it on separate
boards. [Inspect the matched-piece interventions]({SITE}study.html#chapter-14)."""
    common = {"leader": lead, "findings": summary}
    update(
        Path("README.md"),
        {
            **common,
            "ranking": results(rows, False),
            "cost": f"Total [metered Modal app usage](results/modal-costs.json) for both versions: **${cost:.2f}** before credits.",
        },
    )
    board = chess.Board("2r2Bk1/1pqbpp2/p2p2p1/8/3nP1PQ/2P5/P1P5/1K1R1B1R w - - 1 21")
    ranked, _ = predict(load(checkpoint(tag)), board)
    moves = ", ".join(f"`{board.san(m)}` {p:.1%}" for m, p in ranked[:3])
    card = Path("report/MODEL_CARD.md")
    update(
        card,
        {
            **common,
            "ranking": results(rows, True),
            "weights": f"""Default file: [`model.safetensors`]({HUB}/resolve/main/model.safetensors)
(`{tag}`, {first["params"]:,} parameters, FP32). Other weights live in
`<checkpoint ID>/model.safetensors`. The table links directly to all eight files.
Use `--revision v2.0.1` for this release or `--revision v1.0.0` for the original
1.06M attack-feature default. The repository name predates the larger variant.""",
            "moves": f"The default checkpoint's first three moves here are {moves}.",
        },
    )
    text = card.read_text()
    text = re.sub(r"  - name: TinyChess .*", f"  - name: TinyChess v2 ({NAMES[tag]})", text)
    for k in (1, 3):
        text = re.sub(
            rf"(name: Top-{k} accuracy\n +value: )[\d.]+", rf"\g<1>{first[f'top{k}']:.5f}", text
        )
    card.write_text(text)


if __name__ == "__main__":
    main()
