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

from tinychess.experiments import TAGS, checkpoint, leaderboard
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
    assert weights.numel() == sum(p.numel() for p in model.parameters())
    return weights.numpy().astype("<f4").tobytes()


def compile_wasm(cfg, count):
    if cfg.width // cfg.heads != 32 or cfg.width < 128:
        raise ValueError("Runtime expects 32 channels per head and width >= 128")
    linker = shutil.which("wasm-ld") or shutil.which("wasm-ld-21") or ".tools/usr/bin/wasm-ld-21"
    exports = (
        "infer",
        "readout",
        "params",
        "rotary",
        "input",
        "policy",
        "attention",
        "outcome",
        "channel",
        "activation",
        "drops",
    )
    with tempfile.TemporaryDirectory() as td:
        obj, binary = Path(td) / "runtime.o", Path(td) / "runtime.wasm"
        subprocess.run(
            [
                "clang",
                "--target=wasm32",
                f"-DD={cfg.width}",
                f"-DL={cfg.layers}",
                f"-DPARAMS={count}",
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
    runtimes, shapes = {}, {}
    for tag, path in paths.items():
        model = load(path)
        cfg = model.cfg
        count = sum(p.numel() for p in model.parameters())
        if cfg.width not in runtimes:
            runtimes[cfg.width] = b64(compile_wasm(cfg, count))
            shapes[cfg.width] = cfg.layers, cfg.heads, count
        if shapes[cfg.width] != (cfg.layers, cfg.heads, count):
            raise ValueError("Distinct WASM layouts need different runtime keys")
        data = {**vars(cfg), "count": count, "weights": b64(flat_params(model))}
        (assets / f"{tag}.js").write_text(f"weights.{tag}={json.dumps(data)};\n")
    rotary = model.rotation[:, 0::2, :].reshape(64, 16, 16, 2)
    packed = np.stack([rotary[:, i, i].numpy() for i in range(16)], 1)
    bundle = {
        "wasm": runtimes,
        "rotation": b64(packed.astype("<f4").tobytes()),
        "pieces": chess.svg.PIECES,
    }
    (assets / "runtime.js").write_text(f"const assets={json.dumps(bundle)};\n")
    (assets / "knight.svg").write_text(chess.svg.piece(chess.Piece(chess.KNIGHT, chess.WHITE)))


def read_games(panel, tags):
    archive = {}
    for tag in tags:
        archive[tag] = []
        summary = json.loads(Path(f"results/{panel}/{tag}.json").read_text())
        with Path(f"results/{panel}/{tag}.pgn").open() as stream:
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
    return archive


def export_games():
    archive = read_games("arena", TAGS)
    ranking = leaderboard()
    confirmation = read_games("confirmation", ("rl", ranking[0]["tag"]))
    for tag, games in confirmation.items():
        archive[tag].extend(games)
    (WEB / "assets/matches.js").write_text(f"const matches={json.dumps(archive)};\n")
    study = json.loads(Path("results/v2-study.json").read_text())
    puzzles = json.loads(Path("results/puzzles/sample.json").read_text())["samples"]
    research = {
        "ranking": ranking,
        "puzzles": puzzles,
        "paired": json.loads(Path("results/arena/paired.json").read_text()),
        "confirmation": next(
            iter(json.loads(Path("results/confirmation/paired.json").read_text()).values())
        ),
        "models": {tag: study["models"][tag] for tag in TAGS},
    }
    (WEB / "assets/research.js").write_text(f"const research={json.dumps(research)};\n")


if __name__ == "__main__":
    export({name: checkpoint(name) for name in TAGS})
    export_games()
