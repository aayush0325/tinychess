"""RL runs on a single L4 alongside CPU Stockfish reward workers."""

import json
import time
from pathlib import Path

import modal

from tinychess import VOLUME

app = modal.App("tinychess-reinforce")
volume = modal.Volume.from_name(VOLUME)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime")
    .pip_install("chess==1.11.2", "numpy==2.3.5")
    .env({"PYTHONPATH": "/root"})
    .apt_install("stockfish")
    .add_local_dir("tinychess", remote_path="/root/tinychess", ignore=["**/__pycache__/**"])
)


@app.function(
    image=image,
    volumes={"/cache": volume},
    gpu="L4",
    cpu=(8, 12),
    memory=(12288, 24576),
    timeout=1800,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def run(steps: int = 512):
    from tinychess.rl import reinforce

    if not 1 <= steps <= 512:
        raise ValueError("Use 1–512 RL updates")
    root = Path("/cache")

    def validation_nll(tag):
        info = json.loads((root / "models" / tag / "history.json").read_text())
        return min(v["policy_nll"] for v in info["history"])

    source = min(("pieces", "attacks"), key=validation_nll)
    return reinforce(root, source, "/usr/games/stockfish", steps, time.time() + 1710, volume.commit)
