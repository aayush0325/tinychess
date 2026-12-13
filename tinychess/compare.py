"""Bootstrap *differences* with the same opening resamples for all models."""

import json
from pathlib import Path

import numpy as np

from .arena import fit_ratings


def paired(folder: Path):
    rng = np.random.default_rng(42)
    draws = {}
    points = {}
    common = None
    for tag in ("attacks", "pieces", "rl"):
        records = json.loads((folder / f"{tag}.json").read_text())["records"]
        keys = [(r["opening"], r["model_white"], r["elo"]) for r in records]
        if common is None:
            common = keys
            openings = sorted({k[0] for k in keys})
            indices = rng.integers(len(openings), size=(10000, len(openings)))
        if common != keys or any(r["score"] is None for r in records):
            raise ValueError("Expected complete paired games in the same order")
        totals = [sum(r["score"] for r in records if r["opening"] == op) for op in openings]
        levels = [r["elo"] for r in records]
        draws[tag] = fit_ratings(levels, np.array(totals)[indices].sum(1))
        points[tag] = fit_ratings(levels, sum(totals))
    return {
        tag + "_minus_attacks": {
            "delta": float(points[tag] - points["attacks"]),
            "bootstrap_95": np.quantile(draws[tag] - draws["attacks"], [0.025, 0.975]).tolist(),
        }
        for tag in ("pieces", "rl")
    }


if __name__ == "__main__":
    out = Path("results/arena")
    result = paired(out)
    print(result)
    (out / "paired.json").write_text(json.dumps(result, indent=2) + "\n")
