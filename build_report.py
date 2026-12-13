"""Render the paper and shareable figures from saved experiments, entirely offline."""

import json
from pathlib import Path

import chess
import chess.pgn
import chess.svg
import torch
from playwright.sync_api import sync_playwright

from tinychess.encoding import encode
from tinychess.model import load
from tinychess.play import predict

TAGS = ("pieces", "attacks", "rl")
NAMES = {"pieces": "Pieces only", "attacks": "Attack features", "rl": "After RL"}


def read(path):
    return json.loads(Path(path).read_text())


def chart(series, xlabels, ticks):
    """Inline vectors keep text and traces sharp at any zoom in the PDF."""

    def x(i):
        return 47 + i * 590 / (len(xlabels) - 1)

    def y(value):
        return 159 - 140 * (value - ticks[0]) / (ticks[-1] - ticks[0])

    parts = ['<svg class="chart" viewBox="0 0 668 194">']
    for tick in ticks:
        parts.append(
            f'<path class="grid" d="M47 {y(tick)}H637"/>'
            f'<text x="35" y="{y(tick) + 4}" text-anchor="end">{tick:g}</text>'
        )
    for i, label in enumerate(xlabels):
        parts.append(f'<text x="{x(i)}" y="182" text-anchor="middle">{label}</text>')
    for tag, values in series.items():
        coords = " ".join(f"{x(i)},{y(v)}" for i, v in enumerate(values))
        parts.append(f'<polyline class="{tag}" points="{coords}"/>')
        for i, v in enumerate(values):
            parts.append(f'<circle class="{tag}" cx="{x(i)}" cy="{y(v)}" r="3.2"/>')
    return "".join(parts) + "</svg>"


def table(headers, rows):
    head = "".join(f"<th>{k}</th>" for k in headers)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def board_svg(board, move=None, fill=None):
    return chess.svg.board(
        board,
        size=300,
        fill=fill or {},
        arrows=[chess.svg.Arrow(move.from_square, move.to_square, color="var(--violet)")]
        if move
        else [],
        colors={
            "square dark": "var(--dark)",
            "square light": "var(--light)",
            "margin": "var(--walnut)",
            "coord": "var(--paper)",
        },
    )


def attention_boards(board, rows):
    """Use the demo's per-row opacity scale; also give the absolute peak for comparison."""
    panels = []
    for layer in (1, 4, 6):
        row = rows[layer - 1]
        key = int(row.argmax())
        fill = {
            sq: f"color-mix(in srgb,var(--heat) {94 * (v / row[key]) ** 0.82:.2f}%,transparent)"
            for sq, v in enumerate(row)
        }
        panels.append(
            f"<div>{board_svg(board, fill=fill)}"
            f"<b>Layer {layer}</b> · {chess.square_name(key)} {row[key]:.1%}</div>"
        )
    return "".join(panels)


def intervals(arena):
    def x(elo):
        return 150 + (elo - 1660) * 1.75

    parts = ['<svg class="chart estimates" viewBox="0 0 665 140">']
    for tick in range(1660, 1861, 40):
        parts.append(
            f'<path class="grid" d="M{x(tick)} 3V111"/>'
            f'<text x="{x(tick)}" y="131" text-anchor="middle">{tick}</text>'
        )
    for i, (name, r) in enumerate(arena.items()):
        y = i * 38 + 19
        low, high = r["bootstrap_95"]
        elo = r["performance_elo"]
        parts.append(
            f'<text y="{y + 5}" x="0">{NAMES[name]}</text>'
            f'<path class="whisker" d="M{x(low)} {y}H{x(high)}M{x(low)} {y - 6}v12M{x(high)} {y - 6}v12"/>'
            f'<circle class="pieces" cx="{x(elo)}" cy="{y}" r="6"/>'
            f'<text x="662" y="{y + 5}" text-anchor="end">{elo}  [{low}–{high}]</text>'
        )
    return "".join(parts) + "</svg>"


def heads(values):
    body = ""
    for i, layer in enumerate(values):
        row = ""
        for v in layer:
            row += (
                f'<div style="--v:{min(1, (max(0, v) / 0.73) ** 0.55):.3f};"'
                f' class="cell {"high" if v > 0.26 else ""}">{v:.3f}</div>'
            )
        body += f"<b>L{i + 1}</b>{row}"
    return '<div class="heatmap"><span></span><b>H1</b><b>H2</b><b>H3</b><b>H4</b>' + body + "</div>"


def ratings(arena):
    rows = []
    for tag, r in arena.items():
        matches = [f"{g['wins']} / {g['draws']} / {g['losses']}" for g in r["results"].values()]
        rows.append([NAMES[tag], *matches, r["performance_elo"], "–".join(map(str, r["bootstrap_95"]))])
    return table(["Policy", *arena["attacks"]["results"].keys(), "Elo fit", "95% interval"], rows)


def figures():
    torch.set_num_threads(1)
    study = read("results/study.json")
    metrics = study["models"]
    arena = {tag: read(f"results/arena/{tag}.json") for tag in TAGS}
    logs = {tag: read(f"models/{tag}/history.json")["history"] for tag in TAGS}
    bench = read("results/benchmark.json")
    with Path("results/arena/attacks.pgn").open() as stream:
        for _ in range(133):
            example = chess.pgn.read_game(stream)
    board = example.end().parent.board()
    model = load("models/attacks/policy.pt")
    ranked, wdl = predict(model, board)
    with torch.inference_mode():
        maps = model(torch.from_numpy(encode(board))[None], inspect=True)[2]
    rows = maps[0, :, :, chess.H4].mean(1)
    heat = rows[-1]
    example_moves = "".join(f"<dt>{board.san(move)}</dt><dd>{p:.1%}</dd>" for move, p in ranked[:3])
    values = {tag: [v["top1"] * 100 for v in logs[tag][1:]] for tag in TAGS[:2]}
    control = study["random_probe_auc"]
    probe = {tag: metrics[tag]["probe_auc"] for tag in TAGS[:2]}
    probe["control"] = control
    table_rows = []
    for tag in TAGS:
        test, novel = metrics[tag]["test"], metrics[tag]["novel"]
        table_rows.append(
            [
                NAMES[tag],
                f"{test['top1']:.2%}",
                f"{test['top3']:.2%}",
                f"{test['policy_nll']:.3f}",
                f"{novel['top1']:.2%}",
                f"{test['wdl_top1']:.2%}",
            ]
        )
    cpu = bench["latency"]
    miss = chess.Board("1k4r1/2q3r1/p6p/1p3p2/3PQ3/2P2B1P/PP3PPb/R4R1K w - - 0 25")
    return {
        "board": board_svg(board, ranked[0][0]),
        "attention": attention_boards(board, rows),
        "intervals": intervals(arena),
        "best_move": f"{board.san(ranked[0][0])}  {ranked[0][1]:.1%}",
        "legal": str(len(ranked)),
        "wdl": " / ".join(f"{p:.1%}" for p in wdl),
        "example": example_moves,
        "a7": f"{heat[chess.H7]:.1%}",
        "a8": f"{heat[chess.H8]:.1%}",
        "learning": chart(values, [f"{i}M" for i in range(4, 41, 4)], [42, 45, 48, 51, 54]),
        "policy": table(["Policy", "Top 1", "Top 3", "NLL", "Novel top 1", "W/D/L"], table_rows),
        "probe": chart(
            probe, ["Input", "L1", "L2", "L3", "L4", "L5", "L6"], [0.76, 0.82, 0.88, 0.94, 1]
        ),
        "heads": heads(metrics["pieces"]["head_delta_nll"]),
        "ratings": ratings(arena),
        "miss": board_svg(miss, chess.Move.from_uci("e4a8")),
        "latency": table(
            ["Checkpoint", "Median", "95th percentile", "Mating moves found"],
            [
                [
                    NAMES[t],
                    f"{cpu[t]['p50_ms']:.2f} ms",
                    f"{cpu[t]['p95_ms']:.2f} ms",
                    f"{bench['mates_found'][t]} of {bench['mate_positions']}",
                ]
                for t in TAGS
            ],
        ),
    }


def main():
    html = Path("report/paper.html").read_text()
    for key, value in figures().items():
        html = html.replace("{{" + key + "}}", value)
    if "{{" in html:
        raise ValueError("Missing figure")
    # Resolve relative styles and fonts from the same directory as the source.
    temp = Path("report/render.tmp.html")
    temp.write_text(html)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(offline=True, device_scale_factor=2)
            page.goto(temp.resolve().as_uri())
            page.emulate_media(media="print")
            page.evaluate("document.fonts.ready")
            gaps = page.locator("article").evaluate_all("""pages => pages.map(page => Math.round(
                page.querySelector('footer').getBoundingClientRect().top -
                page.querySelector('main').getBoundingClientRect().bottom))""")
            print("Space before each footer (px):", gaps)
            if min(gaps) < 10:
                raise ValueError("Text overlaps a footer")
            page.pdf(
                path="web/report.pdf", prefer_css_page_size=True, print_background=True, tagged=True
            )
            page.emulate_media(media="screen")
            for fig in page.locator("figure[id]").all():
                fig.screenshot(path=f"report/{fig.get_attribute('id')}.png")
            page.locator("#preview").screenshot(path="web/assets/preview.png")
            browser.close()
    finally:
        temp.unlink()


if __name__ == "__main__":
    main()
