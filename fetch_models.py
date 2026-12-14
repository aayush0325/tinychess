"""Download a completed stage, refusing to replace a different local experiment."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tinychess import V2_VOLUME
from tinychess.experiments import ENGINE, SCALE
from tinychess.model import load


def fetch(tag, destination):
    target = destination / tag
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory() as temp:
        for name in ("history.json", "policy.pt"):
            subprocess.run(
                [
                    "modal",
                    "volume",
                    "get",
                    V2_VOLUME,
                    f"models/{tag}/{name}",
                    str(Path(temp) / name),
                ],
                check=True,
            )
        path = Path(temp) / "policy.pt"
        history = json.loads((Path(temp) / "history.json").read_text())
        metadata = torch.load(path, map_location="cpu", weights_only=True)["metadata"]
        best = history["best_step"]
        if best != metadata["history"][-1]["step"] or history["tag"] != tag:
            raise ValueError("Mismatched model and history")
        model = load(path)
        if not all(p.isfinite().all() for p in model.parameters()):
            raise ValueError("Nonfinite weights")
        shutil.copytree(temp, target)
        print(tag, model.cfg, "best step", best, metadata["history"][-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=(*SCALE, *ENGINE))
    parser.add_argument("--destination", type=Path, default=Path("models"))
    torch.set_num_threads(1)
    args = parser.parse_args()
    for name in args.tags:
        fetch(name, args.destination)
