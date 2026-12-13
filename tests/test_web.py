"""Integration checks on the real exported files, with networking disabled."""

from pathlib import Path

import chess
import numpy as np
import pytest
import torch
from playwright.sync_api import sync_playwright

from tinychess.encoding import action, encode
from tinychess.model import load


@pytest.fixture(scope="module")
def page():
    torch.set_num_threads(1)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(Path("web/index.html").resolve().as_uri())
        page.wait_for_function("ready")
        yield page
        browser.close()
        assert not errors


@torch.inference_mode()
def test_wasm_matches_pytorch(page):
    for tag in ["attacks", "pieces", "rl"]:
        page.select_option("#model", tag)
        page.wait_for_function("tag => ready && net.tag === tag", arg=tag)
        model = load(f"models/{tag}/policy.pt")
        for fen in [
            chess.STARTING_FEN,
            "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 2 31",
            "4k3/8/8/8/2Pp4/8/8/4K3 b - c3 0 21",
            "2r1k3/1P6/8/8/8/8/8/4K3 w - - 0 55",
            "2r2Bk1/1pqbpp2/p2p2p1/8/3nP1PQ/2P5/P1P5/1K1R1B1R w - - 1 21",
        ]:
            board = chess.Board(fen)
            moves = sorted(board.legal_moves, key=lambda m: m.uci())
            x = torch.from_numpy(encode(board))[None]
            scores, wdl, attn, _ = model(x, inspect=True)
            probabilities = scores[0, [action(m, board.turn) for m in moves]].softmax(0)
            actual = page.evaluate(
                """fen => {
              const pred = net.predict(new Chess(fen));
              return {moves: Object.fromEntries(pred.ranking.map(m => [m.lan, m.p])), wdl:pred.wdl,
                      row: attentionRow(pred, 'e4', 3, 2)};
            }""",
                fen,
            )
            assert set(actual["moves"]) == {m.uci() for m in moves}
            np.testing.assert_allclose(
                probabilities, [actual["moves"][m.uci()] for m in moves], atol=3e-5
            )
            np.testing.assert_allclose(wdl[0].softmax(0), actual["wdl"], atol=3e-5)
            flip = 0 if board.turn else 56
            row = attn[0, 3, 2, chess.E4 ^ flip, [i ^ flip for i in chess.SQUARES]]
            np.testing.assert_allclose(row, actual["row"], atol=3e-5)


def test_play_review_and_promotion(page):
    page.reload()
    page.wait_for_function("ready")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.click("#sq-e2")
    page.click("#sq-e4")
    page.wait_for_function("cursor === 2")
    page.click("#prev")
    assert page.evaluate("inspecting && game.turn() === 'b'")
    page.click("#sq-c7")
    assert page.inner_text("#query") == "c7"
    page.select_option("#head", "0")
    page.click("#mute")
    assert "→" in page.inner_text("#effect")
    page.click("#load")
    page.fill("#fen", "4k3/1P6/8/8/8/8/7P/4K3 w - - 0 55")
    page.get_by_text("Load position", exact=True).click()
    page.click("#play")
    page.click("#sq-b7")
    page.click("#sq-b8")
    page.get_by_text("b8=N", exact=True).last.click()
    assert page.evaluate("game.get('b8').type === 'n'")
    page.click("#games")
    page.get_by_text("Replay from the opening").click()
    page.wait_for_function("ready && cursor === 6 && inspecting")
    page.click("#forward")
    assert page.evaluate("cursor === 7")
    page.click("#new")
    page.get_by_text("Black", exact=True).click()
    page.wait_for_function("cursor === 1 && flipped")
