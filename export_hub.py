"""Stage a standalone Hugging Face release in dist/hub, without uploading it."""

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from package_demo import package_demo
from tinychess.experiments import TAGS, leaderboard
from tinychess.model import load

OUT = Path("dist/hub")


def export_model(tag, default):
    """The default checkpoint lives at the root, other variants in subfolders."""
    source = Path("models") / tag
    dest = OUT if tag == default else OUT / tag
    dest.mkdir(parents=True, exist_ok=True)
    model = load(source / "policy.pt")
    config = asdict(model.cfg)
    weights = dest / "model.safetensors"
    save_file(
        model.state_dict(),
        weights,
        metadata={"format": "pt", "variant": tag, "config": json.dumps(config, sort_keys=True)},
    )
    description = {
        "architectures": ["Policy"],
        "model_type": "tinychess",
        "variant": tag,
        "dtype": "float32",
        **config,
    }
    (dest / "config.json").write_text(json.dumps(description, indent=2) + "\n")
    shutil.copyfile(source / "history.json", dest / "history.json")
    # In particular, verify the attack flag: both variants have the same shapes.
    restored = load(weights)
    if restored.cfg != model.cfg:
        raise ValueError(f"Configuration mismatch: {tag}")
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
    print(f"Verified {tag}: {sum(p.numel() for p in model.parameters()):,} parameters")


def export_artifacts():
    """Refresh the demo, documentation and manifest alongside the staged weights."""
    demo = package_demo()
    shutil.copyfile(demo, OUT / demo.name)
    shutil.copyfile("report/MODEL_CARD.md", OUT / "README.md")
    shutil.copyfile("web/report.pdf", OUT / "report.pdf")
    sources = [
        "requirements.txt",
        "tinychess/__init__.py",
        "tinychess/encoding.py",
        "tinychess/model.py",
        "tinychess/play.py",
        "tinychess/experiments.py",
        "web/CREDITS.md",
        "web/assets/GPL-3.0.txt",
        "web/assets/alegreya.LICENSE",
        "web/assets/figtree.LICENSE",
        "web/assets/chess.LICENSE",
        "web/assets/katex/LICENSE",
        *[str(p) for p in Path("report").glob("*.png")],
        *[str(p) for p in Path("results").glob("*.json")],
        *[str(p) for p in Path("results/puzzles").glob("*.json")],
        *[str(p) for p in Path("results/confirmation").glob("*") if p.suffix in (".pgn", ".json")],
        "results/teacher.npz",
        "results/arena/paired.json",
        *[f"results/arena/{tag}.{ext}" for tag in TAGS for ext in ("json", "pgn")],
    ]
    for path in sources:
        (OUT / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, OUT / path)
    manifest = []
    for path in sorted(OUT.rglob("*")):
        if (
            path.is_file()
            and path.name != "SHA256SUMS"
            and not {".cache", "__pycache__"}.intersection(path.parts)
        ):
            manifest.append(
                f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(OUT)}"
            )
    (OUT / "SHA256SUMS").write_text("\n".join(manifest) + "\n")


def main():
    torch.set_num_threads(1)
    default = leaderboard()[0]["tag"]
    for tag in TAGS:
        export_model(tag, default)
    export_artifacts()


if __name__ == "__main__":
    main()
