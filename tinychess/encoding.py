"""The player to move always plays up the board. Square 0 is a1."""

import chess
import numpy as np

SQUARES = 64
# Each destination on the eighth rank has three extra underpromotion variants.
DESTINATIONS = 64 + 3 * 8
MAX_LEGAL = 128  # Packed training format only; inference has no such cap.
ROW_SIZE = SQUARES + MAX_LEGAL + 3  # tokens | legal IDs | target slot, WDL, ply


def action(move: chess.Move, turn: chess.Color) -> int:
    flip = 0 if turn else 56
    src, dst = move.from_square ^ flip, move.to_square ^ flip
    if move.promotion and move.promotion != chess.QUEEN:
        dst = 64 + (move.promotion - chess.KNIGHT) * 8 + dst % 8
    return src * DESTINATIONS + dst


def encode(board: chess.Board) -> np.ndarray:
    """16-bit token: occupant (4), our attack types (6), theirs (6).

    Attacks are geometric, so include pinned pieces and defended pieces.
    The native dataset preprocessor implements the same mapping in bulk.
    """
    flip = 0 if board.turn else 56
    tokens = [0] * 64
    for square in chess.scan_forward(board.occupied):
        ours = board.color_at(square) == board.turn
        piece = board.piece_type_at(square) + (0 if ours else 6)
        if chess.BB_SQUARES[square] & board.castling_rights:
            occupant = 13 if ours else 14
        else:
            occupant = piece
        tokens[square ^ flip] |= occupant
        bit = 1 << (piece + 3)
        for target in chess.scan_forward(board.attacks_mask(square)):
            tokens[target ^ flip] |= bit
    if board.has_legal_en_passant():
        tokens[board.ep_square ^ flip] |= 15
    return np.asarray(tokens, dtype=np.uint16).view(np.int16)


def board_from_record(record) -> chess.Board:
    """Reconstruct the original board from a Chessnet v1 packed position."""
    board = chess.Board.empty()
    for i, pieces in enumerate(record["bb"]):
        for sq in chess.scan_forward(int(pieces)):
            board.set_piece_at(sq, chess.Piece(i % 6 + 1, i < 6))
    for i, sq in enumerate((chess.H1, chess.A1, chess.H8, chess.A8)):
        if int(record["castle"]) & (1 << i):
            board.castling_rights |= chess.BB_SQUARES[sq]
    ep = int(record["ep"])
    board.ep_square = None if ep < 0 else ep
    board.fullmove_number = int(record["ply"]) // 2 + 1
    board.halfmove_clock = int(record["halfmove"])
    return board.mirror() if int(record["ply"]) % 2 else board


def chessnet_actions() -> np.ndarray:
    """Translate Chessnet v1's plane * 64 + source to our policy coordinates."""
    directions = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    steps = [(r * d, f * d) for r, f in directions for d in range(1, 8)]
    steps += [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
    steps += [(1, df) for df in (-1, 0, 1) for _ in range(3)]
    table = np.full(73 * 64, -1, dtype=np.int16)
    for plane, (dr, df) in enumerate(steps):
        for src in chess.SQUARES:
            r, f = divmod(src, 8)
            if not (0 <= r + dr < 8 and 0 <= f + df < 8):
                continue
            if plane >= 64 and r != 6:
                continue
            promotion = chess.KNIGHT + (plane - 64) % 3 if plane >= 64 else None
            move = chess.Move(src, chess.square(f + df, r + dr), promotion)
            table[plane * 64 + src] = action(move, chess.WHITE)
    return table
