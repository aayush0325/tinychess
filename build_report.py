"""Render the paper and shareable figures from saved experiments, entirely offline."""

import json
import math
import re
import shutil
from pathlib import Path

import chess
import chess.pgn
import chess.svg
import torch
from playwright.sync_api import sync_playwright

from tinychess.encoding import encode
from tinychess.experiments import NAMES, TAGS, checkpoint, leaderboard
from tinychess.model import load
from tinychess.play import predict


def read(path):
    return json.loads(Path(path).read_text())


def chart(series, xlabels, ticks, positions=None):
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
        xs = positions[tag] if positions else range(len(values))
        coords = " ".join(f"{x(i)},{y(v)}" for i, v in zip(xs, values, strict=True))
        parts.append(f'<polyline class="{tag}" points="{coords}"/>')
        for i, v in zip(xs, values):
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
    lower = min(v["bootstrap_95"][0] for v in arena.values()) // 50 * 50
    upper = math.ceil(max(v["bootstrap_95"][1] for v in arena.values()) / 50) * 50

    def x(elo):
        return 150 + (elo - lower) * 353 / (upper - lower)

    parts = ['<svg class="chart estimates" viewBox="0 0 665 260">']
    for tick in range(lower, upper + 1, 50 if upper - lower <= 400 else 100):
        parts.append(
            f'<path class="grid" d="M{x(tick)} 3V231"/>'
            f'<text x="{x(tick)}" y="254" text-anchor="middle">{tick}</text>'
        )
    for i, (name, r) in enumerate(arena.items()):
        y = i * 29 + 15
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
    return (
        '<div class="heatmap"><span></span><b>H1</b><b>H2</b><b>H3</b><b>H4</b>' + body + "</div>"
    )


def ratings(arena):
    rows = []
    for tag, r in arena.items():
        matches = [f"{g['wins']} / {g['draws']} / {g['losses']}" for g in r["results"].values()]
        rows.append(
            [NAMES[tag], *matches, r["performance_elo"], "–".join(map(str, r["bootstrap_95"]))]
        )
    return table(["Policy", *arena["rl"]["results"].keys(), "Elo fit", "95% interval"], rows)


def difference(comparisons, tag, ref):
    item = comparisons[f"{tag}_minus_{ref}"]
    lo, hi = item["bootstrap_95"]
    return f"{item['delta']:+.1f} [{lo:+.1f}, {hi:+.1f}]".replace("-", "−")


def training_chart(logs):
    points = {}
    for tag in ("pieces", "attacks"):
        points[tag] = [(r["step"] / 1000, 100 * r["top1"]) for r in logs[tag]["history"]]
        points[tag].extend(
            (40 + r["step"] / 1000, 100 * r["top1"]) for r in logs[tag + "77"]["history"]
        )
    points["medium"] = [(r["step"] / 1000, 100 * r["top1"]) for r in logs["medium"]["history"]]
    return chart(
        {k: [v for _, v in pts] for k, pts in points.items()},
        [f"{i}M" for i in range(0, 81, 10)],
        [36, 40, 44, 48, 52, 56],
        {k: [x / 10 for x, _ in pts] for k, pts in points.items()},
    )


def intervention_table(models):
    rows = []
    for tag in ("random", "pieces77", "attacks77", "medium"):
        for kind, item in models[tag]["twins"].items():
            rows.append(
                [
                    NAMES.get(tag, "Untrained"),
                    kind.capitalize(),
                    f"L{item['layer']} H{item['head']}",
                    f"{item['pair_accuracy']:.1%}",
                    f"{item['attacker_attention']:.1%}",
                    f"{item['foil_attention']:.1%}",
                    f"{item['remove_attacker_delta_nll']:+.4f}",
                    f"{item['remove_foil_delta_nll']:+.4f}",
                ]
            )
    return table(["Policy", "Pair", "Head", "Hit", "A", "B", "Δ A", "Δ B"], rows)


def tactic_table(puzzles):
    themes = ["mateIn1", "mateIn2", "mateIn3", "fork", "pin", "skewer"]
    rows = []
    for tag in TAGS:
        d = puzzles[tag]
        scores = [d["buckets"][k] for k in themes]
        rows.append(
            [
                NAMES[tag],
                f"{d['all']['first'] / 4096:.1%}",
                f"{d['all']['solved'] / 4096:.1%}",
                *[f"{v['solved'] / v['count']:.1%}" for v in scores],
            ]
        )
    return table(["Policy", "First", "Line", "M1", "M2", "M3", "Fork", "Pin", "Skewer"], rows)


def figures():
    torch.set_num_threads(1)
    study = read("results/v2-study.json")
    metrics = study["models"]
    ranking = leaderboard()
    leader, runner = ranking[:2]
    winner = leader["tag"]
    arena = {r["tag"]: read(f"results/arena/{r['tag']}.json") for r in ranking}
    confirmation = {tag: read(f"results/confirmation/{tag}.json") for tag in ("rl", winner)}
    comparisons = read("results/arena/paired.json")
    logs = {tag: read(f"models/{tag}/history.json") for tag in TAGS}
    puzzles = {tag: read(f"results/puzzles/{tag}.json") for tag in TAGS}
    bench = read("results/v2-benchmark.json")
    cost = sum(float(r["cost"]) for r in read("results/modal-costs.json"))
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
    probe = {tag: metrics[tag + "77"]["probe_auc"] for tag in ("pieces", "attacks")}
    probe["control"] = metrics["random"]["probe_auc"]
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
    miss = chess.Board("1k4r1/2q3r1/p6p/1p3p2/3PQ3/2P2B1P/PP3PPb/R4R1K w - - 0 25")
    distill = logs["distill"]
    student = next(r for r in distill["history"] if r["step"] == distill["best_step"])
    rl = logs["rl2"]["history"][-1]
    example = next(p for p in read("results/puzzles/sample.json")["samples"] if p["id"] == "000Zo")
    puzzle = chess.Board(example["fen"])
    solution = puzzle.variation_san([chess.Move.from_uci(m) for m in example["line"]])
    winner_move = predict(load(checkpoint(winner)), puzzle)[0][0]
    twins = metrics["pieces77"]["twins"]
    pin = metrics["pieces77"]["pin_auc"]
    split = metrics["pieces77"]["head_delta_nll"]
    effect, layer, head = max(
        (x, i + 1, j + 1) for i, row in enumerate(split) for j, x in enumerate(row)
    )
    agreement = {
        k: [100 * x for x in metrics[t]["lens"]["agreement_with_final"]]
        for k, t in (("pieces", "pieces77"), ("attacks", "attacks77"), ("medium", "medium"))
    }
    rl_audit = bench["rl2"]["audit"]
    gap = difference(read("results/confirmation/paired.json"), winner, "rl")
    cost_rows = [
        [
            NAMES[t],
            f"{logs[t]['history'][-1]['step']:,}",
            f"{logs[t]['history'][-1]['seconds']:.0f} s",
            f"{bench[t]['latency']['p50_ms']:.2f} ms",
            f"{bench[t]['latency']['p95_ms']:.2f} ms",
            f"{checkpoint(t).stat().st_size / 2**20:.2f} MiB",
        ]
        for t in TAGS
    ]
    return {
        "leader": leader["name"],
        "runner": runner["name"],
        "points": f"{leader['points']:g}",
        "elo": str(leader["elo"]),
        "win": str(leader["wins"]),
        "draw": str(leader["draws"]),
        "loss": str(leader["losses"]),
        "interval": "–".join(map(str, leader["interval"])),
        "leader_top1": f"{leader['top1']:.2%}",
        "leader_puzzles": f"{leader['puzzles']:.1%}",
        "cost": f"${cost:.2f}",
        "novel": f"{study['novel_rows']:,}",
        "v1_delta": difference(comparisons, winner, "rl"),
        "confirm_delta": gap,
        "continuation": difference(comparisons, "pieces77", "pieces"),
        "medium_delta": difference(comparisons, "medium", "attacks77"),
        "rl_delta": difference(comparisons, "rl2", "distill"),
        "tie_delta": difference(comparisons, "rl2", "medium"),
        "distill_delta": difference(comparisons, "distill", distill["parent"]),
        "confirmation": ratings(confirmation),
        "parent": NAMES[distill["parent"]],
        "teacher_initial": f"{distill['initial']['teacher_top1']:.2%}",
        "teacher_final": f"{student['teacher_top1']:.2%}",
        "teacher_step": str(student["step"]),
        "teacher_nll": f"{student['teacher_nll']:.4f}",
        "teacher_before": f"{distill['initial']['teacher_nll']:.4f}",
        "rl_engine": logs["rl2"]["engine"],
        "rl_steps": f"{rl['step']:,}",
        "rl_positions": f"{rl['step'] * logs['rl2']['batch']:,}",
        "rl_samples": f"{rl['step'] * logs['rl2']['batch'] * 4:,}",
        "rl_kl": f"{rl['kl']:.4f}",
        "rl_changes": str(rl_audit["changed"]),
        "rl_better": str(rl_audit["better"]),
        "rl_worse": str(rl_audit["worse"]),
        "rl_reward": f"{rl_audit['reward_delta']:+.5f} [{rl_audit['bootstrap_95'][0]:+.5f}, {rl_audit['bootstrap_95'][1]:+.5f}]",
        "tactics": tactic_table(puzzles),
        "puzzle": board_svg(puzzle),
        "solution": solution,
        "pick": f"{puzzle.san(winner_move[0])} ({winner_move[1]:.1%})",
        "probe_auc": f"{probe['pieces'][4]:.4f}",
        "control_auc": f"{probe['control'][4]:.4f}",
        "pins": str(study["pin_positive"]),
        "eligible": f"{study['pin_eligible']:,}",
        "pin_best": f"{max(pin):.4f} at layer {pin.index(max(pin))}",
        "peak": f"layer {layer}, head {head} ({effect:+.3f} nats)",
        "hidden": f"{metrics['attacks77']['hide_attacks']['top1']:.2%}",
        "shown": f"{metrics['attacks77']['novel']['top1']:.2%}",
        "pairs": ", ".join(f"{v['query_pairs']:,} {k}" for k, v in twins.items()),
        "twins": intervention_table(metrics),
        "lens": chart(
            agreement, ["Input", *[f"L{i}" for i in range(1, 9)]], [0, 20, 40, 60, 80, 100]
        ),
        "calibration": table(
            ["Policy", "Move ECE", "WDL ECE", "Brier", "Attack AUC¹", "Pin AUC¹"],
            [
                [
                    NAMES[t],
                    f"{m['calibration']['move']['ece']:.2%}",
                    f"{m['calibration']['wdl']['ece']:.2%}",
                    f"{m['calibration']['brier']:.3f}",
                    f"{max(m['probe_auc']):.4f}",
                    f"{max(m['pin_auc']):.4f}",
                ]
                for t in TAGS
                for m in [metrics[t]]
            ],
        ),
        "audit": table(
            ["Policy", "Same move", "Gap (cp)", "≥200 cp", "Mate / 112", "Δ reward²"],
            [
                [
                    NAMES[t],
                    f"{a['engine_agreement']:.1%}",
                    f"{a['clipped_cp_gap']:.1f}",
                    a["gap_ge_200"],
                    bench[t]["mates"],
                    f"{bench[t]['vs_v1']['reward_delta']:+.4f}",
                ]
                for t in TAGS
                for a in [bench[t]["audit"]]
            ],
        ),
        "board": board_svg(board, ranked[0][0]),
        "attention": attention_boards(board, rows),
        "intervals": intervals(arena),
        "best_move": f"{board.san(ranked[0][0])}  {ranked[0][1]:.1%}",
        "legal": str(len(ranked)),
        "wdl": " / ".join(f"{p:.1%}" for p in wdl),
        "expected": f"{wdl[0] + wdl[1] / 2:.3f}",
        "example": example_moves,
        "a7": f"{heat[chess.H7]:.1%}",
        "a8": f"{heat[chess.H8]:.1%}",
        "learning": training_chart(logs),
        "policy": table(["Policy", "Top 1", "Top 3", "NLL", "Novel top 1", "W/D/L"], table_rows),
        "probe": chart(
            probe, ["Input", "L1", "L2", "L3", "L4", "L5", "L6"], [0.76, 0.82, 0.88, 0.94, 1]
        ),
        "heads": heads(split),
        "ratings": ratings(arena),
        "miss": board_svg(miss, chess.Move.from_uci("e4a8")),
        "latency": table(["Stage", "Updates", "Loop", "CPU p50", "CPU p95", "FP32 .pt"], cost_rows),
    }


def reader(page):
    """Build a responsive, offline edition with the same math, figures and tables."""
    fonts = Path("web/assets/katex")
    fonts.mkdir(exist_ok=True)
    source = Path("web/node_modules/katex")
    shutil.copyfile(source / "LICENSE", fonts / "LICENSE")
    shutil.copyfile(source / "dist/katex.min.css", fonts / "katex.min.css")
    (fonts / "fonts").mkdir(exist_ok=True)
    for font in (source / "dist/fonts").glob("*.woff2"):
        shutil.copyfile(font, fonts / "fonts" / font.name)
    page.evaluate(
        """css => {
        document.querySelector("#preview").remove();
        document.querySelector("script").remove();
        const [math, print] = document.querySelectorAll("link");
        math.href = "assets/katex/katex.min.css";
        const base = document.createElement("style");
        base.textContent = css;
        print.before(base);
        print.href = "reader.css";
        const nav = document.createElement("nav");
        nav.innerHTML = `<div><a href="index.html">TinyChess</a>
          <a href="#contents">Contents</a><a href="report.pdf" download>PDF</a>
          <a href="index.html?tour=1">Board tour</a></div>`;
        const toc = document.createElement("details");
        toc.id = "contents";
        toc.innerHTML = '<summary>In this study</summary><ol></ol>';
        const link = document.createElement("link");
        link.rel = "icon"; link.href = "assets/knight.svg";
        document.head.append(link);
        document.body.prepend(nav);
        document.querySelector("h1").after(toc);
        document.querySelectorAll("article").forEach((el, i) => {
          el.id = "chapter-" + (i+1);
          const item = document.createElement("li");
          const a = document.createElement("a");
          a.href = "#" + el.id;
          a.textContent = el.querySelector("h1,h2").textContent;
          item.append(a);
          toc.querySelector("ol").append(item);
        });
        nav.querySelector('a[href="#contents"]').setAttribute("onclick",
          "document.querySelector('#contents').open=true");
        document.querySelectorAll("table").forEach(el => {
          const wrap = document.createElement("div");
          wrap.className = "table-scroll";
          wrap.tabIndex = 0;
          el.before(wrap);
          wrap.append(el);
        });
        document.querySelectorAll(".equations").forEach(el => el.tabIndex = 0);
        const end = document.createElement("div");
        end.className = "resources";
        end.innerHTML = `<a href="index.html">Play TinyChess</a>
          <a href="index.html#results">Standings</a>
          <a href="https://github.com/aayush0325/tinychess/tree/main/results">Data and PGNs</a>
          <a href="https://huggingface.co/aayush0325/tinychess-1m">Model card</a>`;
        document.body.append(end);
    }""",
        Path("report/print.css").read_text().replace("../web/tokens.css", "tokens.css"),
    )
    html = page.content().replace('href="https://tinychess-1m.vercel.app/', 'href="index.html')
    Path("web/study.html").write_text(html + "\n")


def main():
    html = Path("report/paper.html").read_text()
    for key, value in figures().items():
        html = html.replace("{{" + key + "}}", value)
    if re.search(r"{{\w+}}", html):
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
            page.evaluate(r"""() => {
                const pages = document.querySelectorAll("article");
                pages.forEach((page, i) => {
                  const header = document.createElement("header");
                  header.innerHTML = `<strong>TinyChess</strong><span>${page.dataset.title}</span>`;
                  const footer = document.createElement("footer");
                  footer.innerHTML = `<span>TinyChess v2 · Aayush Khanna</span><span>${i+1} / ${pages.length}</span>`;
                  page.prepend(header);
                  page.append(footer);
                });
                document.querySelectorAll(".equations").forEach(el => {
                  katex.render(el.textContent.trim(), el, {displayMode:true, output:"htmlAndMathml"});
                });
            }""")
            page.evaluate("document.fonts.ready")
            over = page.locator("main").evaluate_all("""els => els.map((el,i) =>
              el.scrollWidth > el.clientWidth + 2 ? i+1 : 0).filter(Boolean)""")
            if over:
                raise ValueError(f"Horizontal overflow: {over}")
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
            reader(page)
            browser.close()
    finally:
        temp.unlink()


if __name__ == "__main__":
    main()
