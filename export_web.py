"""Compile the browser runtime and export ordinary FP32 weights, offline-capable."""

import json
import shutil
import subprocess
import tempfile
from base64 import b64encode
from pathlib import Path

import chess.pgn
import chess.svg
import numpy as np
import torch

from tinychess.model import load

WEB = Path("web")


def flat_params(model):
    params = []

    def layer(module):
        params.extend((module.weight.T if module.weight.ndim == 2 else module.weight, module.bias))

    layer(model.input)
    params.append(model.square)
    for block in model.blocks:
        for m in [block.norm, block.qkv, block.mix, block.mlp[0], block.mlp[1], block.mlp[3]]:
            layer(m)
    for m in [model.norm, model.pointer, model.promote, model.outcome[0], model.outcome[2]]:
        layer(m)
    weights = torch.cat([p.detach().flatten() for p in params])
    assert weights.numel() == sum(p.numel() for p in model.parameters()) == 1062595
    return weights.numpy().astype("<f4").tobytes()


def compile_wasm():
    linker = shutil.which("wasm-ld") or shutil.which("wasm-ld-21") or ".tools/usr/bin/wasm-ld-21"
    exports = ("infer", "params", "rotary", "input", "policy", "attention", "outcome")
    with tempfile.TemporaryDirectory() as td:
        obj, binary = Path(td) / "runtime.o", Path(td) / "runtime.wasm"
        subprocess.run(
            [
                "clang",
                "--target=wasm32",
                "-msimd128",
                "-O3",
                "-ffast-math",
                "-ffreestanding",
                "-c",
                WEB / "runtime.c",
                "-o",
                obj,
            ],
            check=True,
        )
        subprocess.run(
            [
                linker,
                "--no-entry",
                "--strip-all",
                "--allow-undefined",
                *["--export=" + k for k in exports],
                obj,
                "-o",
                binary,
            ],
            check=True,
        )
        return binary.read_bytes()


def b64(blob):
    return b64encode(blob).decode("ascii")


def export(paths):
    torch.set_num_threads(1)
    assets = WEB / "assets"
    assets.mkdir(exist_ok=True)
    for tag, path in paths.items():
        model = load(path)
        data = {"attacks": model.cfg.attacks, "weights": b64(flat_params(model))}
        (assets / f"{tag}.js").write_text(f"weights.{tag}={json.dumps(data)};\n")
    rotary = model.rotation[:, 0::2, :].reshape(64, 16, 16, 2)
    packed = np.stack([rotary[:, i, i].numpy() for i in range(16)], 1)
    bundle = {
        "wasm": b64(compile_wasm()),
        "rotation": b64(packed.astype("<f4").tobytes()),
        "pieces": chess.svg.PIECES,
    }
    (assets / "runtime.js").write_text(f"const assets={json.dumps(bundle)};\n")
    (assets / "knight.svg").write_text(chess.svg.piece(chess.Piece(chess.KNIGHT, chess.WHITE)))


def export_games():
    archive = {}
    for tag in ("pieces", "attacks", "rl"):
        archive[tag] = []
        summary = json.loads(Path(f"results/arena/{tag}.json").read_text())
        with Path(f"results/arena/{tag}.pgn").open() as stream:
            for row in summary["records"]:
                game = chess.pgn.read_game(stream)
                assert game is not None and not game.errors
                moves = [m.uci() for m in game.mainline_moves()]
                assert len(moves) == row["plies"]
                white = game.headers["White"] == f"TinyChess {tag}"
                assert white == row["model_white"]
                result = {"1-0": int(white), "0-1": int(not white), "1/2-1/2": 0.5, "*": None}
                assert result[game.headers["Result"]] == row["score"]
                archive[tag].append(
                    {
                        "elo": row["elo"],
                        "white": white,
                        "score": row["score"],
                        "book": game.headers["Book"],
                        "moves": moves,
                    }
                )
            assert chess.pgn.read_game(stream) is None
    (WEB / "assets/matches.js").write_text(f"const matches={json.dumps(archive)};\n")


if __name__ == "__main__":
    export({name: Path("models") / name / "policy.pt" for name in ("attacks", "pieces", "rl")})
    export_games()
