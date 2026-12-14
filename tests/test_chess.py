import chess
import numpy as np
import pytest
import torch

from tinychess.arena import HOLDOUT, OPENINGS, fit_ratings
from tinychess.circuits import remove_messages, twins
from tinychess.encoding import action, chessnet_actions, encode
from tinychess.model import Config, Policy, rotation_matrices
from tinychess.rl import advantages
from tinychess.study import auc


@pytest.mark.parametrize(
    "fen",
    [
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/2pP4/8/8/8/4K3 w - c6 0 11",
        "2r1k3/1P6/8/8/8/8/8/4K3 w - - 0 55",
    ],
)
def test_special_moves_and_mover_symmetry(fen):
    board = chess.Board(fen)
    assert np.array_equal(encode(board), encode(board.mirror()))
    ids = [action(m, True) for m in board.legal_moves]
    assert len(set(ids)) == len(ids)
    assert set(ids) == {action(m, False) for m in board.mirror().legal_moves}
    assert set(ids) <= set(chessnet_actions())


def test_rotary_translation_and_axes():
    r = rotation_matrices(32)
    assert torch.allclose(r[chess.A1] @ r[chess.C2].T, r[chess.B4] @ r[chess.D5].T, atol=1e-6)
    assert not torch.equal(r[chess.B1], r[chess.A2])
    assert torch.allclose(r @ r.mT, torch.eye(32), atol=1e-6)


@torch.inference_mode()
def test_pieces_only_never_sees_attack_bits():
    torch.set_num_threads(1)
    tokens = torch.from_numpy(encode(chess.Board()))[None]
    policy = Policy(Config(False))
    before, _, maps, _ = policy(tokens, inspect=True)
    after = policy(tokens & 15)[0]
    torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(maps.sum(-1), torch.ones_like(maps[..., 0]))


def test_leave_one_out_and_scoring():
    a = advantages(torch.tensor([[1.0, 0.0, -1.0], [1.0, 1.0, 1.0]]))
    assert a.tolist() == [[1.5, 0, -1.5], [0, 0, 0]]
    assert auc(torch.tensor([0.0, 1.0, 1.0, 2.0]), torch.tensor([0, 0, 1, 1])) == 0.875
    assert fit_ratings([1400, 1800], 1) == pytest.approx(1600)
    assert fit_ratings([1500] * 10, 9) == pytest.approx(1500 + 400 * np.log10(9))
    assert np.isneginf(fit_ratings([1500], 0))


def test_confirmation_avoids_transpositions():
    starts = set()
    for line in (*OPENINGS, *HOLDOUT):
        board = chess.Board()
        for move in line.split():
            board.push_san(move)
        assert board.ply() == 6
        key = tuple(board.fen().split()[:4])
        assert key not in starts, line
        starts.add(key)


@torch.inference_mode()
def test_edge_intervention_respects_blockers_and_removes_hooks():
    board = chess.Board("r3k2r/p7/8/8/8/8/8/4K3 w - - 0 1")
    target, foil, mask = twins([board], "cpu")["rook"]
    assert not mask[0, chess.A6]  # blocked by a7
    assert mask[0, chess.H6]
    assert target[0, chess.H6] == chess.H8 and foil[0, chess.H6] == chess.A8
    model = Policy(Config(False)).eval()
    tokens = torch.from_numpy(encode(board))[None]
    before, _, maps, _ = model(tokens, inspect=True)
    empty = remove_messages(model, tokens, 0, 1, maps[:, 0, 1], target, mask & False)
    edited = remove_messages(model, tokens, 0, 1, maps[:, 0, 1], target, mask)
    assert not torch.allclose(before, edited)
    torch.testing.assert_close(before, empty)
    torch.testing.assert_close(before, model(tokens, inspect=True)[0])
