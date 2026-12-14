"""Bootstrap *differences* with the same opening resamples for all models."""

import json
from pathlib import Path

import numpy as np

from .arena import fit_ratings
from .experiments import NAMES, TAGS


def paired(folder: Path, tags=("attacks", "pieces", "rl")):
    rng = np.random.default_rng(42)
    draws = {}
    points = {}
    common = None
    for tag in tags:
        report = json.loads((folder / f"{tag}.json").read_text())
        records = report["records"]
        keys = [(r["opening"], r["model_white"], r["elo"]) for r in records]
        if common is None:
            common = keys
            settings = report["engine"], report["nodes"], report.get("panel", "arena")
            openings = sorted({k[0] for k in keys})
            expected = {
                (op, side, elo)
                for op in openings
                for side in (False, True)
                for elo in {k[2] for k in keys}
            }
            if set(keys) != expected:
                raise ValueError("Each opening needs both colors at every level")
            indices = rng.integers(len(openings), size=(10000, len(openings)))
        if settings != (report["engine"], report["nodes"], report.get("panel", "arena")):
            raise ValueError("Different engines or node limits")
        if (
            common != keys
            or len(set(keys)) != len(keys)
            or any(r["score"] is None for r in records)
        ):
            raise ValueError("Expected complete paired games in the same order")
        totals = [sum(r["score"] for r in records if r["opening"] == op) for op in openings]
        levels = [r["elo"] for r in records]
        draws[tag] = fit_ratings(levels, np.array(totals)[indices].sum(1))
        points[tag] = fit_ratings(levels, sum(totals))
    return {
        tag + "_minus_" + reference: {
            "delta": float(points[tag] - points[reference]),
            "bootstrap_95": np.quantile(draws[tag] - draws[reference], [0.025, 0.975]).tolist(),
        }
        for i, tag in enumerate(tags)
        for reference in tags[:i]
    }


def standings(results):
    """Rank by total points over the common schedule (ties: fixed experiment order)."""
    study = json.loads((results / "v2-study.json").read_text())
    bench = json.loads((results / "v2-benchmark.json").read_text())
    rows = []
    for tag in TAGS:
        arena = json.loads((results / "arena" / f"{tag}.json").read_text())
        metrics = study["models"][tag]
        puzzles = json.loads((results / "puzzles" / f"{tag}.json").read_text())["all"]
        audit = bench[tag]["audit"]
        scores = [r["score"] for r in arena["records"]]
        if len(scores) != 192 or arena["games"] != len(scores):
            raise ValueError(f"Incomplete schedule for {tag}")
        rows.append(
            {
                "tag": tag,
                "name": NAMES[tag],
                "params": bench[tag]["params"],
                "points": sum(scores),
                "games": len(scores),
                "wins": scores.count(1),
                "draws": scores.count(0.5),
                "losses": scores.count(0),
                "elo": arena["performance_elo"],
                "interval": arena["bootstrap_95"],
                "top1": metrics["test"]["top1"],
                "top3": metrics["test"]["top3"],
                "nll": metrics["test"]["policy_nll"],
                "novel": metrics["novel"]["top1"],
                "first": puzzles["first"] / puzzles["count"],
                "gap": audit["clipped_cp_gap"],
                "mates": bench[tag]["mates"],
                "engine": audit["engine_agreement"],
                "puzzles": puzzles["solved"] / puzzles["count"],
                "p50_ms": bench[tag]["latency"]["p50_ms"],
            }
        )
    return sorted(rows, key=lambda r: -r["points"])


if __name__ == "__main__":
    out = Path("results/arena")
    result = paired(out, ("attacks", "pieces", *TAGS[2:]))
    ranking = standings(out.parent)
    for row in ranking:
        print(row["tag"], row["points"], row["elo"], row["interval"])
    (out / "paired.json").write_text(json.dumps(result, indent=2) + "\n")
    (out.parent / "leaderboard.json").write_text(json.dumps(ranking, indent=2) + "\n")
    panel = out.parent / "confirmation"
    winner = ranking[0]["tag"]
    if (panel / f"{winner}.json").exists() and winner != "rl":
        confirmation = paired(panel, ("rl", winner))
        print("Separate confirmation:", confirmation)
        (panel / "paired.json").write_text(json.dumps(confirmation, indent=2) + "\n")
