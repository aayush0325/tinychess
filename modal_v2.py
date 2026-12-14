"""Finite v2 experiments. All fitting, including ridge probes, runs on Modal."""

import time
from pathlib import Path

import modal

from tinychess import V2_VOLUME

app = modal.App("tinychess-v2")
volume = modal.Volume.from_name(V2_VOLUME, create_if_missing=True)
mounts = {"/cache": volume}
source = {"remote_path": "/root/tinychess", "ignore": ["**/__pycache__/**"]}
prep_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "ca-certificates")
    .pip_install("numpy==2.3.5", "chess==1.11.2", "huggingface-hub>=1.0,<3")
    .env({"HF_HUB_DISABLE_XET": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "90"})
    .add_local_dir("tinychess", **source)
)
torch_base = (
    modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime")
    .pip_install("chess==1.11.2", "numpy==2.3.5")
    .env({"PYTHONPATH": "/root"})
)
train_image = torch_base.add_local_dir("tinychess", **source)
teacher_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("stockfish")
    .pip_install("chess==1.11.2", "numpy==2.3.5")
    .env({"OPENBLAS_NUM_THREADS": "1"})
    .add_local_dir("tinychess", **source)
)


@app.function(
    image=prep_image,
    volumes=mounts,
    cpu=(8, 12),
    memory=(8192, 32768),
    timeout=720,
    max_containers=1,
    retries=0,
    scaledown_window=2,
)
def stage():
    from tinychess.data import prepare

    prepare(Path("/cache"), 77, threads=10)
    volume.commit()


@app.function(
    image=train_image,
    volumes=mounts,
    gpu="H100",
    cpu=(2, 4),
    memory=(8192, 32768),
    timeout=2730,
    retries=0,
    max_containers=3,
    scaledown_window=2,
)
def supervised(tag: str, expires: float):
    import torch

    from tinychess.learn import train
    from tinychess.model import Config

    root = Path("/cache")
    medium = tag == "medium"
    seconds = 2660 if medium else 835
    deadline = min(expires, time.time() + seconds)
    if not (root / "packed/train-00076.npy").exists():
        raise ValueError("Finish the 77-shard preparation first")
    parent = {"pieces77": "pieces", "attacks77": "attacks", "medium": None}[tag]
    shards = 77 if medium else 37
    with torch.cuda.stream(torch.cuda.Stream()):
        info = train(
            root,
            tag != "pieces77",
            shards,
            shards * 1000,
            1000,
            44,
            deadline,
            volume.commit,
            tag=tag,
            parent=parent,
            start_shard=0 if medium else 40,
            config=Config(True, width=192, layers=8, heads=6) if medium else None,
            peak_lr=0.00115 if medium else 0.00045,
        )
    return tag, info["best_step"], info["history"][-1]


@app.local_entrypoint()
def scale(group: str = "all"):
    # Shared absolute deadlines also bound work if a preempted job is rescheduled.
    start = time.time()
    tags = {"medium": ("medium",), "base": ("pieces77", "attacks77")}
    names = tags["medium"] + tags["base"] if group == "all" else tags[group]
    jobs = [(t, start + (2690 if t == "medium" else 865)) for t in names]
    for result in supervised.starmap(jobs, order_outputs=False):
        print(result, flush=True)


@app.function(
    image=teacher_image,
    volumes=mounts,
    cpu=(14, 16),
    memory=(4096, 8192),
    timeout=1100,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def teacher():
    from tinychess.teacher import targets

    result = targets(Path("/cache"), "/usr/games/stockfish")
    volume.commit()
    print(result)


@app.function(
    image=torch_base.apt_install("stockfish").add_local_dir("tinychess", **source),
    volumes=mounts,
    gpu="L4",
    cpu=(10, 12),
    memory=(12288, 32768),
    timeout=1350,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def refine(distill_steps: int = 1507):
    from tinychess.refine import distill, reinforce

    root = Path("/cache")
    start = time.time()
    print(distill(root, start + 370, volume.commit, limit=distill_steps))
    print(reinforce(root, "/usr/games/stockfish", start + 1300, volume.commit))


@app.function(
    image=train_image,
    volumes=mounts,
    gpu="H100",
    cpu=(2, 4),
    memory=(4096, 32768),
    timeout=290,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def probe():
    from tinychess.research import study_v2

    print("Novel rows", study_v2(Path("/cache"), volume.commit))
