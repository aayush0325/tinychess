"""Train matched baselines on Modal. The local entrypoint only submits jobs."""

import time
from pathlib import Path

import modal

from tinychess import VOLUME

app = modal.App("tinychess-pair")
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
    memory=(8192, 32768),
    timeout=2250,
    max_containers=2,
    retries=0,
    scaledown_window=2,
)
def supervised(attacks: bool, shards: int, steps: int, expires: float):
    import torch

    from tinychess.learn import train

    deadline = min(expires, time.time() + 2160)
    with torch.cuda.stream(torch.cuda.Stream()):
        return train(Path("/cache"), attacks, shards, steps, 1000, 42, deadline, volume.commit)


@app.local_entrypoint()
def main(shards: int = 40, steps: int = 40000):
    if not 1 <= shards <= 40 or not 1 <= steps <= shards * 1000:
        raise ValueError("Use up to 40 shards and up to 1,000 updates per shard")
    expires = time.time() + 2220
    jobs = [(attacks, shards, steps, expires) for attacks in (False, True)]
    for result in supervised.starmap(jobs, order_outputs=False):
        print(result["tag"], "best step:", result["best_step"], result["history"][-1])
