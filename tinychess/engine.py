"""Common Stockfish discovery and fixed-size UCI sessions."""

import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import chess.engine


def stockfish_path(path=None):
    for candidate in (
        path,
        os.environ.get("STOCKFISH"),
        shutil.which("stockfish"),
        "/usr/games/stockfish",
        ".tools/usr/games/stockfish",
    ):
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise FileNotFoundError("Install Stockfish, or set STOCKFISH to its executable path")


@contextmanager
def open_engine(path=None):
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path(path))
    try:
        engine.configure({"Threads": 1, "Hash": 16})
        yield engine
    finally:
        engine.quit()
