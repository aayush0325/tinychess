"""Integration checks on the real exported files, with networking disabled."""

from pathlib import Path

import chess
import numpy as np
import pytest
import torch
from playwright.sync_api import sync_playwright

from tinychess.circuits import remove_messages, twins
from tinychess.encoding import action, encode
from tinychess.experiments import TAGS, leaderboard
from tinychess.model import load


@pytest.fixture(scope="module")
def page():
    torch.set_num_threads(1)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(Path("web/index.html").resolve().as_uri() + "?tour=0")
        page.wait_for_function("ready")
        yield page
        browser.close()
        assert not errors


@torch.inference_mode()
def test_wasm_matches_pytorch(page):
    assert page.evaluate("net.tag") == leaderboard()[0]["tag"]
    for tag in TAGS:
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
            scores, wdl, attn, states = model(x, inspect=True)
            probabilities = scores[0, [action(m, board.turn) for m in moves]].softmax(0)
            actual = page.evaluate(
                """fen => {
              const pred = net.predict(new Chess(fen));
              return {moves: Object.fromEntries(pred.ranking.map(m => [m.lan, m.p])), wdl:pred.wdl,
                      row: attentionRow(pred, 'e4', net.layers-1, net.heads-1),
                      channel: net.channel(pred, 2, net.width-1),
                      lens: Array.from({length:net.layers}, (_,i) => {
                        const {move,p} = net.lens(pred,i+1); return [move.lan,p];
                      })};
            }""",
                fen,
            )
            assert set(actual["moves"]) == {m.uci() for m in moves}
            np.testing.assert_allclose(
                probabilities, [actual["moves"][m.uci()] for m in moves], atol=3e-5
            )
            np.testing.assert_allclose(wdl[0].softmax(0), actual["wdl"], atol=3e-5)
            flip = 0 if board.turn else 56
            row = attn[0, -1, -1, chess.E4 ^ flip, [i ^ flip for i in chess.SQUARES]]
            np.testing.assert_allclose(row, actual["row"], atol=3e-5)
            expected = states[2][0, [i ^ flip for i in chess.SQUARES], -1]
            np.testing.assert_allclose(expected, actual["channel"], atol=3e-5)
            for state, (lan, prob) in zip(states[1:], actual["lens"], strict=True):
                policy = model.readout(state)[0]
                probs = policy[0, [action(m, board.turn) for m in moves]].softmax(0)
                assert prob == pytest.approx(float(probs.max()), abs=3e-5)
                assert prob == pytest.approx(
                    float(probs[moves.index(chess.Move.from_uci(lan))]), abs=3e-5
                )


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


def test_tour_restores_board_and_puzzle(page):
    page.goto(Path("web/index.html").resolve().as_uri() + "?puzzle=000Zo")
    page.wait_for_function("ready && solving")
    assert page.is_hidden("#moves")
    page.click("#sq-e8")
    page.click("#sq-e1")
    assert page.evaluate("cursor === 2 && game.turn() === 'b'")
    before = page.evaluate("[game.fen(), query, flipped, net.tag, cursor]")
    page.click("#tour-start")
    page.click("#topic-4")
    assert page.evaluate("query === 'h4' && game.turn() === 'w'")
    page.keyboard.press("ArrowRight")
    assert page.is_visible("#mute")
    page.click("#topic-6")
    assert page.locator(".trace-row").count() == page.evaluate("net.layers")
    page.keyboard.press("Escape")
    page.wait_for_function("solving && !tour.open")
    assert page.evaluate("[game.fen(), query, flipped, net.tag, cursor]") == before
    page.click("#sq-e1")
    page.click("#sq-f1")
    assert page.evaluate("game.isCheckmate() && !solving")
    page.click("#prev")
    assert page.is_visible("#moves")
    page.click("#metrics button[data-view=tactics]")
    assert "Solved" in page.inner_text("#columns")
    assert page.locator("#standings tr").count() == len(TAGS)
    assert page.evaluate("Object.values(matches).flat().length") == 1920


def test_duel_pause_and_review(page):
    page.click("#new")
    page.get_by_text("Watch model vs. model").click()
    page.select_option("#white-bot", "medium")
    page.select_option("#black-bot", "pieces")
    page.get_by_text("Start match", exact=True).click()
    page.wait_for_function("ready && net.tag === 'pieces' && cursor === 1")
    page.click("#pause")
    assert page.evaluate("duel.paused && cursor === 1")
    page.click("#map-mode")
    page.fill("#channel", "99")
    assert "99" in page.inner_text("#channel-title")
    page.click("#pause")
    page.wait_for_function("cursor === 2 && net.tag === 'medium' && ready")
    page.click("#prev")
    assert page.evaluate("duel.paused && cursor === 1 && timeline.length === 2")


@torch.inference_mode()
def test_knight_interventions_match_frozen_policy(page):
    page.goto(Path("web/index.html").resolve().as_uri() + "?study=knights")
    page.wait_for_function("ready && net.tag === 'pieces77'")
    board = chess.Board(page.evaluate("game.fen()"))
    model = load("models/pieces77/policy.pt")
    x = torch.from_numpy(encode(board))[None]
    orig, _, maps, _ = model(x, inspect=True)
    true, foil, mask = twins([board], "cpu")["knight"]
    moves = list(board.legal_moves)
    for i, key in enumerate((None, true, foil)):
        page.locator("#knights button").nth(i).click()
        scores = orig if key is None else remove_messages(model, x, 0, 3, maps[:, 0, 3], key, mask)
        probs = scores[0, [action(m, board.turn) for m in moves]].softmax(0)
        actual = page.evaluate("Object.fromEntries(result.ranking.map(m=>[m.lan,m.p]))")
        np.testing.assert_allclose(probs, [actual[m.uci()] for m in moves], atol=3e-5)
    page.click("#tour-start")
    page.get_by_role("tab", name="Outlook").click()
    assert page.evaluate(
        "document.getElementById('tour-copy').textContent.includes(pct(result.wdl[0]))"
    )
    page.click("#tour-skip")
    page.wait_for_function("!tour.open && knightCut === 2")
    assert page.evaluate("game.fen()") == board.fen()


def test_tour_keeps_spotlight_clear_on_rotation(page):
    page.goto(Path("web/index.html").resolve().as_uri() + "?tour=1")
    page.wait_for_function("tour.open")
    page.evaluate("document.fonts.ready")
    tabs = page.get_by_role("tab")
    assert tabs.count() == 8
    for width, height in [(320, 568), (568, 320), (800, 600), (390, 844)]:
        page.set_viewport_size({"width": width, "height": height})
        for i in range(tabs.count()):
            tabs.nth(i).click()
            assert page.evaluate("""() => {
              const spot = document.querySelector('#spotlight').getBoundingClientRect();
              const panel = document.querySelector('#guide').getBoundingClientRect();
              return [spot, panel].every(r => r.width && r.height && r.top >= 0 &&
                r.left >= 0 && r.right <= innerWidth && r.bottom <= innerHeight) &&
                (panel.left >= spot.right || panel.right <= spot.left ||
                 panel.top >= spot.bottom || panel.bottom <= spot.top);
            }"""), (width, height, i)
    page.get_by_role("button", name="Finish").click()
    page.wait_for_function("!tour.open && game.fen() === startFen")


def test_offline_study_links_back_to_experiment(page):
    page.goto(Path("web/study.html").resolve().as_uri())
    page.evaluate("document.fonts.ready")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.locator("article").count() == 17
    assert page.locator(".equations .katex math").count() == 22
    assert page.evaluate("document.fonts.check('16px KaTeX_Main')")
    # Scrolling to the last column must not leave a partial measurement
    # visible under the pinned name, e.g. 1.432 appearing as 432.
    assert page.locator(".table-scroll").evaluate_all("""tables => tables.every(table => {
      table.scrollLeft = table.scrollWidth;
      const [label, ...metrics] = Array.from(table.querySelectorAll("th"),
        cell => cell.getBoundingClientRect());
      return metrics.every(col => col.right <= label.right + 1 || col.left >= label.right - 1);
    })""")
    page.click('nav a[href="#contents"]')
    page.click('#contents a[href="#chapter-14"]')
    page.click('#chapter-14 a[href*="study=knights"]')
    page.wait_for_url("**/index.html?study=knights")
    page.wait_for_function("ready && net.tag === 'pieces77'")
    page.get_by_text("Drop attacker", exact=True).click()
    assert "82.2% to 22.7%" in page.inner_text("#knight-effect")


def test_default_tour_reopens_on_reload_and_respects_deep_links(page):
    home = Path("web/index.html").resolve().as_uri()
    page.goto(home)
    page.wait_for_function("tour.open")
    page.click("#tour-skip")
    page.wait_for_function("!tour.open && game.fen() === startFen")
    page.select_option("#model", "pieces")
    page.wait_for_function("ready && net.tag === 'pieces'")
    assert not page.is_visible("#tour")
    page.reload()
    page.wait_for_function("tour.open")
    assert page.get_by_role("tab", name="Board").get_attribute("aria-selected") == "true"
    page.keyboard.press("Escape")
    page.wait_for_function("!tour.open && game.fen() === startFen")
    page.goto(home + "?model=rl2")
    page.wait_for_function("ready && net.tag === 'rl2'")
    assert not page.is_visible("#tour")
    page.goto(home + "#results")
    page.wait_for_function("ready")
    assert not page.is_visible("#tour")
