"""Greedy legal play: one network call per turn, no lookahead."""

import argparse
from pathlib import Path

import chess
import torch

from .encoding import action, encode
from .experiments import checkpoint, leaderboard
from .model import load


@torch.inference_mode()
def predict(model, board: chess.Board):
    moves = list(board.legal_moves)
    if not moves:
        raise ValueError("Cannot play from a terminal position")
    x = torch.from_numpy(encode(board))[None]
    scores, wdl = model(x)
    indices = [action(move, board.turn) for move in moves]
    probs = scores[0, indices].softmax(dim=-1).tolist()
    ranking = sorted(zip(moves, probs), key=lambda pair: -pair[1])
    return ranking, wdl[0].softmax(0).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Defaults to the arena leader")
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    parser.add_argument("--human", choices=["white", "black"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    default = Path("model.safetensors")
    model = load(
        args.checkpoint or (default if default.exists() else checkpoint(leaderboard()[0]["tag"]))
    )
    board = chess.Board(args.fen)
    if not board.is_valid():
        parser.error("Invalid position")
    while not board.is_game_over(claim_draw=True):
        print(board.unicode(borders=True, orientation=args.human != "black"))
        if args.human and board.turn == (args.human == "white"):
            try:
                text = input("Your move (SAN or UCI, q to quit): ").strip()
                if text == "q":
                    return
                move = board.parse_san(text)
                if not move:
                    raise ValueError("Null move")
                board.push(move)
            except ValueError:
                print("Enter a legal move.")
        else:
            ranked, wdl = predict(model, board)
            print("  ".join(f"{board.san(m)} {p:.1%}" for m, p in ranked[:5]))
            print("Mover W/D/L:", " / ".join(f"{p:.1%}" for p in wdl))
            if not args.human:
                return
            board.push(ranked[0][0])
    print(board, board.result(claim_draw=True), sep="\n")


if __name__ == "__main__":
    main()
