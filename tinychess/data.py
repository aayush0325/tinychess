"""Download pinned game-disjoint Lichess splits and prepare compact training rows."""

import argparse
import ctypes
import hashlib
import json
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

from .encoding import MAX_LEGAL, ROW_SIZE, chessnet_actions

REPO = "nikaata007/chessnet-lichess-2000plus"
REVISION = "ecba752c60e34f2d76ce1022d4f82641ecd26390"
HEADER = "https://raw.githubusercontent.com/Disservin/chess-library/e6ef6b7a54a38534864f4cdafe8354162cd3e23e/include/chess.hpp"
HEADER_HASH = "de387ae9e154a46d05416fbb147a05028ac33473d35514dca38a121e25bec6aa"


def download(root: Path, name: str) -> Path:
    return Path(
        hf_hub_download(REPO, "shards/" + name, repo_type="dataset", revision=REVISION, local_dir=root)
    )


def compiler(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    header = root / "chess.hpp"
    if not header.exists():
        header.write_bytes(urllib.request.urlopen(HEADER, timeout=60).read())
    if hashlib.sha256(header.read_bytes()).hexdigest() != HEADER_HASH:
        raise ValueError(f"Wrong chess-library header checksum: {header}")
    source = Path(__file__).with_name("pack.cpp")
    lib = root / "pack.so"
    if not lib.exists() or lib.stat().st_mtime < max(source.stat().st_mtime, header.stat().st_mtime):
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fopenmp",
                "-DNDEBUG",
                "-fPIC",
                "-shared",
                "-I",
                str(root),
                str(source),
                "-o",
                str(lib),
            ],
            check=True,
        )
    fn = ctypes.CDLL(str(lib.resolve())).pack
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    fn.restype = ctypes.c_int
    return fn


def convert(records: np.ndarray, pack, threads: int) -> np.ndarray:
    if records.dtype.itemsize != 106 or not records.flags.c_contiguous or len(records) > 1_000_000:
        raise ValueError("Expected one contiguous Chessnet v1 shard or slice")
    rows = np.empty((len(records), ROW_SIZE), dtype=np.int16)
    failures = pack(records.ctypes.data, rows.ctypes.data, len(records), MAX_LEGAL, threads)
    if failures:
        raise ValueError(f"{failures} invalid positions or legal lists longer than {MAX_LEGAL}")
    targets = chessnet_actions()[records["move"]]
    matches = rows[:, 64:-3] == targets[:, None]
    if (targets < 0).any() or not (matches.sum(1) == 1).all():
        raise ValueError("Played move must appear exactly once in every legal list")
    rows[:, -3] = matches.argmax(1)
    rows[:, -2] = records["wdl"]
    rows[:, -1] = records["ply"]
    return rows


def prepare(root: Path, shards: int, threads: int, heldout: int = 50000):
    """Fetch ahead while packing. No GPU is required for this stage."""
    if not 1 <= shards <= 78 or threads < 1 or heldout < 1:
        raise ValueError("Use 1–78 shards, positive thread and evaluation counts")
    pack = compiler(root)
    splits = json.loads(download(root, "manifest.json").read_text())["splits"]
    items = [splits[s]["shards"][0] for s in ("val", "test")] + splits["train"]["shards"][:shards]

    def fetch(item):
        path = download(root, item["file"])
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Bad source file checksum: {path}")
        return path

    out = root / "packed"
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in pool.map(fetch, items):
            records = np.load(path, mmap_mode="r")
            if not path.name.startswith("train"):
                records = records[:heldout]
            dest = out / path.name
            if not dest.exists() or np.load(dest, mmap_mode="r").shape != (len(records), ROW_SIZE):
                rows = convert(records, pack, threads)
                with dest.with_suffix(".tmp").open("wb") as f:
                    np.save(f, rows)
                dest.with_suffix(".tmp").replace(dest)
                del rows
            print(f"{dest.name}: {len(records):,} examples", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--heldout", type=int, default=50000)
    args = parser.parse_args()
    prepare(args.data, args.shards, args.threads, args.heldout)
