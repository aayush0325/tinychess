"""Stage the pinned data once on CPU, independently of either GPU run."""

from pathlib import Path

import modal

from tinychess import VOLUME

volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
app = modal.App("tinychess-prep")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "ca-certificates")
    .pip_install("numpy==2.3.5", "chess==1.11.2", "huggingface-hub>=1.0,<3")
    .env({"HF_HUB_DISABLE_XET": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "90"})
    .add_local_dir("tinychess", remote_path="/root/tinychess", ignore=["**/__pycache__/**"])
)


@app.function(
    image=image,
    volumes={"/cache": volume},
    cpu=(6, 8),
    memory=(8192, 16384),
    timeout=750,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def stage(shards: int = 40):
    from tinychess.data import prepare

    if not 1 <= shards <= 40:
        raise ValueError("Use 1–40 shards")
    prepare(Path("/cache"), shards, threads=10)
    volume.commit()
