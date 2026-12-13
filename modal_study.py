"""Run the frozen-state probe fits and held-out analysis on Modal."""

import json
from pathlib import Path

import modal

from tinychess import VOLUME

app = modal.App("tinychess-probes")
volume = modal.Volume.from_name(VOLUME)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime")
    .pip_install("chess==1.11.2", "numpy==2.3.5")
    .env({"PYTHONPATH": "/root"})
    .add_local_dir("tinychess", remote_path="/root/tinychess", ignore=["**/__pycache__/**"])
)


@app.function(
    image=image,
    volumes={"/cache": volume},
    gpu="H100",
    cpu=(2, 4),
    memory=(4096, 16384),
    timeout=450,
    max_containers=1,
    retries=0,
    scaledown_window=2,
)
def run():
    from tinychess.study import study

    root = Path("/cache")
    info = json.loads((root / "models/attacks/history.json").read_text())
    size = study(root, info["shards"])
    volume.commit()
    return size
