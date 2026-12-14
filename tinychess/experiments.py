"""Stable checkpoint IDs shared by evaluation, browser, paper and Hub exports."""

import json
from pathlib import Path

BASE = ("pieces", "attacks", "rl")
SCALE = ("pieces77", "attacks77", "medium")
ENGINE = ("distill", "rl2")
TAGS = BASE + SCALE + ENGINE
NAMES = {
    "pieces": "Pieces · 40M",
    "attacks": "Attacks · 40M",
    "rl": "RL · v1",
    "pieces77": "Pieces · 77M",
    "attacks77": "Attacks · 77M",
    "medium": "Medium · 77M",
    "distill": "Stockfish student",
    "rl2": "RL · v2",
}


def checkpoint(tag):
    return Path("models") / tag / "policy.pt"


def leaderboard():
    """The first row is the public default. All releases consume this same ranking."""
    return json.loads((Path(__file__).parents[1] / "results/leaderboard.json").read_text())
