const $ = id => document.getElementById(id);
const {Chess} = ChessJS;
const side = color => color === "w" ? "White" : "Black";
const pct = value => (100 * value).toFixed(1) + "%";
const board = $("board");
const dialog = $("settings");
const startFen = new Chess().fen();
const names = {p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king"};
const labels = Object.fromEntries(research.ranking.map(r => [r.tag, r.name]));
const leader = research.ranking[0];
const knightPuzzle = research.puzzles.find(p => p.id === "00Lnf");
let net, result, base, game = new Chess(), human = "w", flipped = false, inspecting = false;
let selected, query = "e2", layer = 3, head = -1, muted = false, pending, request = 0;
let timeline = [], cursor = 0, initial = startFen, ready = false;
let replayLabel = "", puzzle = null, solving = false, comparison = "play";
let channels = false;
let knightCut = 0;
let duel = null;
const squares = new Map();

function button(text, handler, cls = "") {
  const el = document.createElement("button");
  el.textContent = text;
  el.className = cls;
  el.onclick = handler;
  return el;
}

function createBoard() {
  $("pieces").innerHTML = Object.values(assets.pieces).join("");
  for (let i = 0; i < 64; i++) {
    const name = squareName(i);
    const el = button("", () => choose(name), "sq");
    el.id = "sq-" + name;
    el.classList.toggle("dark", ((i >> 3) + i) % 2 === 0);
    el.innerHTML = '<span class="heat"></span><svg aria-hidden="true" viewBox="0 0 45 45"><use/></svg>';
    el.tabIndex = name === "e2" ? 0 : -1;
    el.onfocus = () => {
      for (const sq of squares.values()) sq.tabIndex = -1;
      el.tabIndex = 0;
    };
    el.onkeydown = event => {
      const delta = {ArrowLeft: -1, ArrowRight: 1, ArrowDown: -8, ArrowUp: 8}[event.key];
      if (!delta) return;
      event.preventDefault();
      const target = i + delta * (flipped ? -1 : 1);
      if (Math.abs(target % 8 - i % 8) <= 1) squares.get(squareName(target))?.focus();
    };
    squares.set(name, el);
  }
  orient();
}

function orient() {
  const order = [...Array(64).keys()].map(i => squareName(i ^ (flipped ? 7 : 56)));
  board.replaceChildren(...order.map(sq => squares.get(sq)));
  for (const [id, str] of [["files", files], ["ranks", "87654321"]]) {
    $(id).innerHTML = [...str].map((_, i) => `<span>${str[flipped ? 7-i : i]}</span>`).join("");
  }
}

function drawBoard() {
  const last = timeline[cursor - 1];
  const legal = selected ? game.moves({square: selected, verbose: true}) : [];
  for (const [name, el] of squares) {
    const p = game.get(name);
    const move = legal.find(m => m.to === name);
    const desc = p ? side(p.color) + " " + names[p.type] : "empty";
    el.setAttribute("aria-label", `${name}, ${desc}${move ? ", legal destination" : ""}`);
    el.querySelector("use").setAttribute("href", p ? "#" + desc.toLowerCase().replace(" ", "-") : "");
    el.classList.toggle("target", Boolean(move));
    el.classList.toggle("capture", Boolean(move?.captured));
    el.classList.toggle("selected", name === selected);
    el.classList.toggle("last", last?.from === name || last?.to === name);
    el.classList.remove("suggest");
  }
  drawMap();
}

function drawMap() {
  $("query").textContent = query;
  const show = $("show-map").checked && !solving;
  const channel = Number($("channel").value);
  $("channel-slider").hidden = $("channel-title").hidden = !channels;
  $("map-title").hidden = $("head").parentElement.hidden = channels;
  $("channel-title").textContent = `Channel ${channel} of ${net?.width || ""}`;
  $("map-mode").textContent = channels ? "Back to attention" : "Explore hidden channels";
  $("map-help").textContent = channels ?
    "A hidden value per square after this layer. Violet is positive, teal negative. Shading scales to the largest magnitude. Values are not probabilities." :
    "Inspect a square to see its attention in violet. Select a head to mute it and test its effect on the move.";
  const row = !result || solving ? Array(64).fill(0) : channels ?
    net.channel(result, layer+1, channel-1) : attentionRow(result, query, layer, head);
  const peak = Math.max(...row.map(Math.abs));
  const format = v => channels ? v.toFixed(2) : pct(v);
  row.forEach((v, i) => {
    const el = squares.get(squareName(i));
    el.firstChild.classList.toggle("negative", v < 0);
    el.firstChild.style.opacity = show && peak ? .94 * (Math.abs(v) / peak) ** .82 : 0;
    el.classList.toggle("query", Boolean(!channels && show && result && squareName(i) === query));
    el.title = show && result ? `${channels ? "Channel "+channel+" at" : query+" to"} ${squareName(i)}: ${format(v)}` : squareName(i);
  });
  const top = row.map((v, i) => ({v, i})).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 4);
  $("targets").innerHTML = result && !solving ? top.map(t =>
    `<span><b>${squareName(t.i)}</b> ${format(t.v)}</span>`).join("") : "";
  $("layers").querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", i === layer));
  $("trace").querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", i === layer));
  if (head >= 0 && result) {
    const delta = research.models[net.tag].head_delta_nll[layer][head];
    $("cohort").textContent = `On 4,096 boards, muting this head changed move log loss by ${delta >= 0 ? "+" : ""}${delta.toFixed(3)} nats.`;
  }
}

function selectLayer(i) {
  layer = i;
  if (muted) update({keepQuery:true});
  else drawMap();
}

function configureControls() {
  $("channel").max = net.width;
  layer = Math.min(layer, net.layers - 1);
  if (head >= net.heads) head = -1;
  muted = false;
  knightCut = 0;
  if (isKnightStudy()) focusKnights();
  $("layers").replaceChildren();
  for (let i = 0; i < net.layers; ++i)
    $("layers").append(button(i + 1, () => selectLayer(i)));
  $("head").replaceChildren(new Option("Average", -1));
  for (let i = 0; i < net.heads; ++i) $("head").add(new Option(`Head ${i+1}`, i));
  $("head").value = head;
  $("architecture").textContent = `${(net.count/1e6).toFixed(2)}M parameters · ${net.layers} layers · ${net.heads} heads · 2D RoPE`;
  drawStandings();
}

function drawLens() {
  $("trace").replaceChildren();
  if (!result || solving || !$("lens").open) return;
  for (let depth = 1; depth <= net.layers; depth++) {
    const {move, p} = net.lens(result, depth);
    const row = button("", () => selectLayer(depth - 1), "trace-row");
    row.setAttribute("aria-pressed", depth - 1 === layer);
    row.innerHTML = `<span>Layer ${depth}</span><b>${move.san}</b><div class="track"><div style="width:${pct(p)}"></div></div><span>${pct(p)}</span>`;
    $("trace").append(row);
  }
}

function drawAnalysis() {
  $("moves").replaceChildren();
  $("lens").hidden = !result;
  drawLens();
  for (const section of document.querySelectorAll("aside .analysis")) section.hidden = solving;
  $("challenge").hidden = !puzzle;
  $("solution").hidden = !solving;
  $("knights").hidden = !result || !isKnightStudy();
  if (!$("knights").hidden) drawKnights();
  if (solving) return;
  $("timing").textContent = result ? `${result.ms.toFixed(1)} ms` : "";
  $("perspective").textContent = `${side(game.turn())}’s outlook`;
  const wdl = result?.wdl ?? [0, 0, 0];
  $("wdl").textContent = result ? ["Win", "Draw", "Loss"].map((v, i) =>
    `${v} ${pct(wdl[i])}`).join("  ·  ") : "";
  [...$("outcome").children].forEach((el, i) => el.style.width = `${100 * wdl[i]}%`);
  $("ablation").hidden = head === -1 || !result;
  $("effect").textContent = "";
  $("mute").textContent = muted ? "Restore head" : "Mute this head";
  $("mute").setAttribute("aria-pressed", muted);
  if (!result) {
    $("moves").textContent = ready ? "Game over. Step back to study a move." : "Loading weights…";
    return;
  }
  if (muted) {
    const before = base.ranking[0], after = result.ranking[0];
    $("effect").textContent = `${before.san} ${pct(before.p)} → ${after.san} ${pct(after.p)}`;
  }
  for (const m of result.ranking.slice(0, 4)) {
    const el = button("", () => {
      if (!inspecting && game.turn() !== human) return;
      if (duel) duel.paused = true;
      push(m);
    }, "candidate");
    el.title = "Play " + m.san;
    el.innerHTML = `<b>${m.san}</b><div class="track"><div style="width:${pct(m.p)}"></div></div><span>${pct(m.p)}</span>`;
    const emphasize = state => [m.from, m.to].forEach(s => squares.get(s).classList.toggle("suggest", state));
    el.onmouseenter = el.onfocus = () => emphasize(true);
    el.onmouseleave = el.onblur = () => emphasize(false);
    $("moves").append(el);
  }
}

function drawHistory() {
  $("prev").disabled = !cursor || solving;
  $("forward").disabled = cursor === timeline.length || solving;
  $("ply").textContent = cursor ? `${cursor} / ${timeline.length}` : "Start";
  const record = $("record");
  record.replaceChildren();
  if (!timeline.length) {
    record.innerHTML = `<p class="empty">${solving ? "Play the puzzle to reveal the model’s moves." : "No moves yet."}</p>`;
    if (!solving) record.append(button("Study a mate against Stockfish", studyMate, "text"));
    return;
  }
  const first = initial.split(" ");
  const offset = (Number(first[5]) - 1) * 2 + (first[1] === "b" ? 1 : 0);
  timeline.forEach((move, i) => {
    const half = i + offset;
    if (half % 2 === 0 || i === 0) {
      const n = document.createElement("span");
      n.textContent = `${1 + Math.floor(half / 2)}${half % 2 ? "…" : "."}`;
      record.append(n);
    }
    const entry = button(move.san, () => go(i + 1), i + 1 === cursor ? "current" : "");
    entry.disabled = solving;
    record.append(entry);
  });
  const active = record.querySelector(".current");
  record.scrollTop = active ? active.offsetTop - record.querySelector("button").offsetTop - 36 : 0;
}

function status() {
  if (game.isCheckmate()) return `${side(game.turn() === "w" ? "b" : "w")} wins`;
  if (game.isStalemate()) return "Stalemate";
  if (game.isThreefoldRepetition()) return "Draw by repetition";
  if (game.isDraw()) return "Draw";
  return `${side(game.turn())} to move${game.inCheck() ? " · Check" : ""}`;
}

function update({keepQuery = false} = {}) {
  clearTimeout(pending);
  selected = null;
  if (!isKnightStudy() || muted) knightCut = 0;
  const done = game.isGameOver();
  const robot = !inspecting && game.turn() !== human && !duel;
  $("status").textContent = status();
  $("play").setAttribute("aria-pressed", !inspecting);
  $("inspect-mode").setAttribute("aria-pressed", inspecting);
  $("duel").hidden = !duel;
  if (duel) {
    $("duel-names").textContent = `White: ${labels[duel.w]} · Black: ${labels[duel.b]}`;
    $("pause").textContent = duel.paused ? "Resume" : "Pause";
    $("pause").disabled = done;
  }
  $("hint").textContent = !ready ? "Loading the local model…" :
    solving ? `Puzzle ${puzzle.id} · ${puzzle.rating}. Find ${side(human)}’s ${cursor ? "next" : "best"} move.` :
    puzzle && replayLabel ? replayLabel :
    done ? "Game over. Step back to inspect the position or start another game." :
    duel ? duel.paused ? "Paused. Select a square to inspect or resume from this position." :
      `${labels[duel[game.turn()]]} is choosing a move for ${side(game.turn())}.` :
    inspecting ? replayLabel || "Select a square to inspect it. Choose a candidate move to explore a new line." :
    robot ? "TinyChess is choosing a reply…" :
    `You play ${side(human)}. Select a piece, then its destination.`;
  base = ready && !done ? net.predict(game) : null;
  result = base && (muted || knightCut) ?
    net.predict(game, muted ? net.heads * layer + head : -1, knightCut) : base;
  if (result && !keepQuery) query = result.ranking[0].from;
  drawBoard();
  drawAnalysis();
  drawHistory();
  if (result && robot && !solving) pending = setTimeout(() => push(base.ranking[0]), 420);
  if (duel && !duel.paused && result) {
    if (net.tag !== duel[game.turn()]) {
      $("model").value = duel[game.turn()];
      loadModel();
    } else {
      pending = setTimeout(() => push(base.ranking[0]), 1000);
    }
  }
}

function push(move) {
  if (solving) {
    const played = game.move(move);
    if (played.lan !== puzzle.line[cursor] && !game.isCheckmate()) {
      game.undo();
      selected = null;
      drawBoard();
      $("hint").textContent = `${played.san} differs from the puzzle line. Try another move.`;
      return;
    }
    timeline.push(played);
    cursor++;
    if (game.isCheckmate() || cursor === puzzle.line.length) {
      solving = false;
      inspecting = true;
      replayLabel = `Solved ${puzzle.id}. Step back to compare your moves with ${labels[net.tag]}.`;
    } else {
      timeline.push(game.move(puzzle.line[cursor++]));
    }
    update();
    return;
  }
  puzzle = null;
  replayLabel = "";
  const played = game.move(move);
  timeline.splice(cursor, timeline.length, played);
  cursor++;
  update();
}

function choose(name) {
  if (!ready || !result) return;
  if (inspecting) {
    channels = false;
    query = name;
    $("show-map").checked = true;
    drawMap();
    return;
  }
  if (game.turn() !== human) return;
  const moves = result.ranking.filter(m => m.from === selected && m.to === name);
  if (moves.length > 1) {
    openDialog("Promote to");
    for (const m of moves)
      $("dialog-body").append(button(m.san, () => { dialog.close(); push(m); }));
  } else if (moves.length) {
    push(moves[0]);
  } else {
    selected = name !== selected && game.get(name)?.color === human ? name : null;
    query = selected || result.ranking[0].from;
    drawBoard();
  }
}

function go(position) {
  if (duel) duel.paused = true;
  inspecting = true;
  while (cursor > position) { game.undo(); cursor--; }
  while (cursor < position) game.move(timeline[cursor++]);
  update();
}

function restart(fen, color, inspect) {
  const next = new Chess(fen);
  if (next.isAttacked(next.findPiece({type: "k", color: next.turn() === "b" ? "w" : "b"})[0], next.turn()))
    throw new Error("The player who just moved cannot be in check");
  game = next;
  duel = null;
  channels = false;
  puzzle = null;
  solving = false;
  initial = game.fen();
  human = color || game.turn();
  timeline = [];
  replayLabel = "";
  cursor = 0;
  inspecting = inspect;
  muted = false;
  flipped = human === "b" && !inspect;
  orient();
  dialog.close();
  update();
}

function openDialog(title) {
  if (duel && !duel.paused) {
    duel.paused = true;
    update({keepQuery:true});
  }
  $("dialog-title").textContent = title;
  $("dialog-body").replaceChildren();
  dialog.showModal();
}

async function loadModel() {
  const tag = $("model").value;
  const id = ++request;
  ready = false;
  $("tour-start").disabled = true;
  update();
  try {
    if (!weights[tag]) await new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = `assets/${tag}.js`;
      script.onload = resolve;
      script.onerror = reject;
      document.head.append(script);
    });
    if (id !== request) return;
    net.select(tag);
    configureControls();
    ready = true;
    update({keepQuery: inspecting});
    $("tour-start").disabled = false;
    document.dispatchEvent(new Event("model-ready"));
  } catch (error) {
    if (id !== request) return;
    ready = false;
    $("moves").textContent = "Checkpoint unavailable.";
    $("hint").textContent = "Open the full web folder in a browser with WebAssembly SIMD support.";
    console.error(error);
  }
}

function replayGame(tag, index, ply) {
  const m = matches[tag][index];
  if (!m) return;
  const replay = new Chess();
  const line = m.moves.map(uci => replay.move(uci));
  restart(startFen, m.white ? "w" : "b", true);
  replayLabel = `${index >= leader.games ? "Confirmation game" : "Game"} ${index % leader.games + 1}: ${labels[tag]} as ${m.white ? "White" : "Black"} vs. Stockfish ${m.elo}.`;
  timeline = line;
  go(Math.min(ply, timeline.length));
  $("model").value = tag;
  loadModel();
}

function studyMate() {
  layer = 5;
  $("show-map").checked = true;
  replayGame("attacks", 132, 40);
  query = "h4";
  drawMap();
}

function studyMiss() {
  restart("1k4r1/2q3r1/p6p/1p3p2/3PQ3/2P2B1P/PP3PPb/R4R1K w - - 0 25", null, true);
  query = "e4";
  $("model").value = "rl";
  loadModel();
}

function isKnightStudy() {
  return inspecting && !puzzle && initial === knightPuzzle.fen && !cursor;
}

function focusKnights() {
  const pair = research.models[net.tag].twins.knight;
  query = "d4";
  layer = pair.layer - 1;
  head = pair.head - 1;
  $("head").value = head;
  $("show-map").checked = true;
  channels = muted = false;
}

function studyKnights() {
  restart(knightPuzzle.fen, "w", true);
  $("model").value = "pieces77";
  loadModel();
}

function drawKnights() {
  const {layer:l, head:h} = research.models[net.tag].twins.knight;
  const weights = attentionRow(base, "d4", l-1, h-1);
  const weight = name => pct(weights[squareIndex(name)]);
  $("knight-pair").textContent = `Layer ${l}, head ${h}: d4 gives ${weight("c6")} attention to the knight on c6 and ${weight("g8")} to g8. Only c6 attacks d4.`;
  [...$("knights").querySelectorAll("button")].forEach((b, i) =>
    b.setAttribute("aria-pressed", !muted && i === knightCut));
  const mate = pred => pct(pred.ranking.find(m => m.lan === "h5f7").p);
  $("knight-effect").textContent = muted ? "The entire selected head is muted. Choose a comparison above to restore it." :
    knightCut ? `Qf7# changed from ${mate(base)} to ${mate(result)}. The ${knightCut === 1 ? "attacking" : "other"} knight’s message was removed at all nine eligible squares. Attention weights stay fixed in this head.` :
    "Remove one knight’s message at each square attacked by exactly one of the pair. Watch the probability of Qf7#.";
}

$("knights").querySelectorAll("button").forEach((b, i) => {
  b.onclick = () => {
    focusKnights();
    knightCut = i;
    update({keepQuery:true});
  };
});

function startPuzzle(item) {
  restart(item.fen, null, false);
  puzzle = item;
  solving = true;
  update();
}

function showSolution() {
  const replay = new Chess(initial);
  timeline = puzzle.line.map(uci => replay.move(uci));
  solving = false;
  replayLabel = `Puzzle ${puzzle.id} · ${puzzle.rating}. Step through the Lichess solution below.`;
  go(0);
}

function puzzlesDialog() {
  openDialog("Try a Lichess puzzle");
  const body = $("dialog-body");
  body.innerHTML = `<p>Solve the recorded line before comparing your moves with the model. Your opponent’s replies follow the puzzle.</p>
    <label>Theme<select id="theme">
      <option value="">All themes</option><option value="mateIn1">Mate in one</option>
      <option value="mateIn2">Mate in two</option><option value="mateIn3">Mate in three</option>
      <option value="fork">Fork</option><option value="pin">Pin</option><option value="skewer">Skewer</option>
      <option value="discoveredAttack">Discovered attack</option><option value="endgame">Endgame</option>
    </select></label>
    <label>Rating<select id="difficulty">
      <option value="0">Any rating</option><option value="1">Under 1200</option>
      <option value="2">1200–1599</option><option value="3">1600–1999</option><option value="4">2000+</option>
    </select></label>
    <label>Puzzle by rating<select id="puzzle-list"></select></label>`;
  const list = $("puzzle-list");
  const puzzles = [...research.puzzles].sort((a, b) => a.rating - b.rating);
  let choices;
  const start = button("Start puzzle", () => startPuzzle(choices[list.selectedIndex]), "primary");
  const random = button("Pick at random", () => startPuzzle(choices[Math.floor(Math.random()*choices.length)]));
  function filter() {
    const theme = $("theme").value;
    const [min,max] = [[0,Infinity],[0,1200],[1200,1600],[1600,2000],[2000,Infinity]][$("difficulty").value];
    choices = puzzles.filter(p => (!theme || p.themes.includes(theme)) && p.rating >= min && p.rating < max);
    list.replaceChildren(...choices.map(item =>
      new Option(`${item.rating} · ${item.id} · ${side(item.fen.split(" ")[1])} to move`, item.id)));
    start.disabled = random.disabled = list.disabled = !choices.length;
    if (!choices.length) list.add(new Option("No puzzles match. Change a filter."));
    random.textContent = `Pick at random (${choices.length.toLocaleString("en")} puzzles)`;
  }
  $("theme").onchange = $("difficulty").onchange = filter;
  filter();
  body.append(start, random);
}

function duelDialog() {
  openDialog("Model vs. model");
  const body = $("dialog-body");
  body.innerHTML = `<p>Watch two checkpoints play from the starting position. Pause at any move to study the board.</p>
    <label>White<select id="white-bot"></select></label>
    <label>Black<select id="black-bot"></select></label>`;
  for (const r of research.ranking) {
    $("white-bot").add(new Option(r.name, r.tag));
    $("black-bot").add(new Option(r.name, r.tag));
  }
  $("white-bot").value = $("model").value;
  $("black-bot").value = $("model").value === "rl" ? leader.tag : "rl";
  body.append(button("Start match", () => {
    const w = $("white-bot").value, b = $("black-bot").value;
    restart(startFen, "w", true);
    duel = {w,b,paused:false};
    $("model").value = w;
    loadModel();
  }, "primary"));
}

function drawStandings() {
  const views = {
    play: {
      columns: ["Points", "Elo fit", "W–D–L", "95% interval"],
      cells: r => [r.points, r.elo, `${r.wins}–${r.draws}–${r.losses}`, r.interval.join("–")],
      note: "192 games per model, both colors of 32 openings. The Elo fit is relative to Stockfish settings 1320, 1600 and 1900. Intervals resample openings."
    },
    learn: {
      columns: ["Top 1", "Top 3", "Novel", "Log loss"],
      cells: r => [pct(r.top1), pct(r.top3), pct(r.novel), r.nll.toFixed(3)],
      note: "Human moves on 50,000 test positions. Novel excludes boards found in the 77M training pool. Lower log loss is better."
    },
    tactics: {
      columns: ["First move", "Solved", "Mate / 112", "Gap (cp)"],
      cells: r => [pct(r.first), pct(r.puzzles), r.mates, r.gap.toFixed(1)],
      note: "4,096 Lichess puzzles, 112 human mating finishes and a separate 1,024-position engine audit. Gap is the mean clipped centipawn deficit to Stockfish’s choice."
    },
    inside: {
      columns: ["Attack AUC", "Pin AUC", "Move ECE", "Knights"],
      cells: r => {
        const m = research.models[r.tag];
        return [Math.max(...m.probe_auc).toFixed(4), Math.max(...m.pin_auc).toFixed(4),
          pct(m.calibration.move.ece), pct(m.twins.knight.pair_accuracy)];
      },
      note: "Peak attack and pin probe AUROC across layers. Attack flags give most models the attack answer directly. Lower move calibration error (ECE) is better. Knights counts how often the selected head favored the attacking knight across 6,788 pairs."
    },
  };
  const {columns, cells, note} = views[comparison];
  $("protocol").textContent = note + " Select a checkpoint to try it on the board.";
  $("columns").innerHTML = `<tr><th>Checkpoint</th>${columns.map(c => `<th>${c}</th>`).join("")}</tr>`;
  $("standings").replaceChildren();
  if (!net?.tag) return;
  for (const r of research.ranking) {
    const row = document.createElement("tr");
    row.innerHTML = `<th scope="row"></th>${cells(r).map(c => `<td>${c}</td>`).join("")}`;
    const pick = button(r.name, () => {
      if (duel) duel.paused = true;
      $("model").value = r.tag;
      loadModel();
      $("model").focus({preventScroll:true});
      document.querySelector("main").scrollIntoView();
    });
    if (r.tag === net.tag) pick.setAttribute("aria-current", "true");
    row.firstChild.append(pick);
    $("standings").append(row);
  }
  const ref = net.tag === leader.tag ? research.ranking[1] : leader;
  const pair = research.paired[`${net.tag}_minus_${ref.tag}`];
  const reverse = research.paired[`${ref.tag}_minus_${net.tag}`];
  const delta = pair ? pair.delta : -reverse.delta;
  const ci = pair ? pair.bootstrap_95 : reverse.bootstrap_95.map(x => -x).reverse();
  const sign = n => (Math.round(n) > 0 ? "+" : "") + Math.round(n);
  $("contrast").textContent = `${labels[net.tag]} vs. ${ref.name}: ${sign(delta)} Elo (paired 95% interval ${sign(ci[0])} to ${sign(ci[1])}). ${ci[0] <= 0 && ci[1] >= 0 ? "The interval includes a tie." : ""}`;
  const check = research.confirmation;
  const ties = research.ranking.filter(r => r.points === leader.points);
  const tie = ties.length > 1 ? `${ties.map(r => r.name).join(" and ")} tied for first. Fixed experiment order makes ${leader.name} the default. ` : "";
  $("confirmation").textContent = `${tie}On 32 separate openings, ${leader.name} vs. RL v1: ${sign(check.delta)} Elo (paired 95% interval ${sign(check.bootstrap_95[0])} to ${sign(check.bootstrap_95[1])}). These 384 games did not count toward the standings.`;
}

function gamesDialog() {
  openDialog("Stockfish games");
  const body = $("dialog-body");
  body.innerHTML = `<p>Replay a recorded game, then switch checkpoints on any move.</p>
    <label>Model<select id="recorded-model"></select></label>
    <label id="panel-label">Match set<select id="panel"><option value="main">Tournament</option><option value="check">Confirmation</option></select></label>
    <label>Stockfish setting<select id="level"></select></label>
    <label>Game<select id="game-list"></select></label>`;
  const tag = $("recorded-model"), level = $("level"), list = $("game-list");
  for (const name of Object.keys(matches)) tag.add(new Option(labels[name], name));
  tag.value = $("model").value;
  function filterGames() {
    list.replaceChildren();
    matches[tag.value].forEach((m, i) => {
      if (m.elo !== Number(level.value) || (i >= leader.games) !== ($("panel").value === "check")) return;
      const outcome = {0:"Loss", 1:"Win", 0.5:"Draw"}[m.score] || "Unfinished";
      list.add(new Option(`${i % leader.games + 1}. ${m.book} · ${m.white ? "White" : "Black"} · ${outcome}`, i));
    });
  }
  function levels() {
    $("panel-label").hidden = matches[tag.value].length === leader.games;
    if ($("panel-label").hidden) $("panel").value = "main";
    level.replaceChildren();
    for (const elo of new Set(matches[tag.value].map(m => m.elo))) level.add(new Option(elo, elo));
    filterGames();
  }
  tag.onchange = levels;
  $("panel").onchange = filterGames;
  level.onchange = filterGames;
  levels();
  body.append(button("Replay from the opening", () => replayGame(tag.value, Number(list.value), 6), "primary"));
  body.append(button("Watch model vs. model", duelDialog));
  body.append(button("Which knight attacks?", studyKnights));
  body.append(button("Study the missed mate after RL", studyMiss));
}

$("model").onchange = () => {
  if (duel) duel.paused = true;
  loadModel();
};
$("pause").onclick = () => {
  duel.paused = !duel.paused;
  muted = false;
  update({keepQuery:true});
};
$("play").onclick = () => {
  duel = null;
  if (!solving) puzzle = null;
  inspecting = false;
  muted = false;
  update();
};
$("inspect-mode").onclick = () => {
  if (solving) return showSolution();
  if (duel) duel.paused = true;
  inspecting = true;
  $("show-map").checked = true;
  update({keepQuery:true});
};
$("flip").onclick = () => { flipped = !flipped; orient(); };
$("prev").onclick = () => go(cursor - 1);
$("forward").onclick = () => go(cursor + 1);
$("show-map").onchange = drawMap;
$("channel").oninput = drawMap;
$("map-mode").onclick = () => {
  if (duel) duel.paused = true;
  channels = !channels;
  head = -1;
  muted = false;
  $("head").value = -1;
  $("show-map").checked = true;
  inspecting = true;
  update({keepQuery:true});
};
$("head").onchange = () => {
  head = Number($("head").value);
  muted = false;
  update({keepQuery:true});
};
$("mute").onclick = () => {
  if (duel) duel.paused = true;
  inspecting = true;
  muted = !muted;
  update({keepQuery:true});
};
$("lens").ontoggle = drawLens;
$("puzzles").onclick = puzzlesDialog;
$("solution").onclick = showSolution;
$("next-puzzle").onclick = () => startPuzzle(research.puzzles[(research.puzzles.indexOf(puzzle)+1) % research.puzzles.length]);
for (const btn of $("metrics").children) btn.onclick = () => {
  comparison = btn.dataset.view;
  for (const item of $("metrics").children) item.setAttribute("aria-pressed", item === btn);
  drawStandings();
};
$("new").onclick = () => {
  openDialog("Play as");
  for (const color of ["w", "b"]) $("dialog-body").append(
    button(side(color), () => restart(startFen, color, false)));
  $("dialog-body").append(button("Watch model vs. model", duelDialog));
};
$("close").onclick = () => dialog.close();
$("load").onclick = () => {
  openDialog("Inspect a position");
  const body = $("dialog-body");
  body.innerHTML = '<label>FEN<input type="text" id="fen" spellcheck="false"></label><p class="error" role="alert"></p>';
  $("fen").value = game.fen();
  $("fen").select();
  const submit = button("Load position", () => {
    try { restart($("fen").value.trim(), null, true); }
    catch { body.querySelector("p").textContent = "Enter a valid FEN with both kings and a legal side to move."; }
  }, "primary");
  body.append(submit);
  $("fen").onkeydown = e => { if (e.key === "Enter") submit.click(); };
};
$("games").onclick = gamesDialog;
for (const r of research.ranking) $("model").add(new Option(r.name, r.tag));
createBoard();
try {
  net = new Network();
  const url = new URLSearchParams(location.search);
  const study = url.get("study");
  const item = research.puzzles.find(p => p.id === url.get("puzzle"));
  if (Object.hasOwn(labels, url.get("model"))) $("model").value = url.get("model");
  if (study === "mate") studyMate();
  else if (study === "miss") studyMiss();
  else if (study === "knights") studyKnights();
  else {
    if (item) startPuzzle(item);
    loadModel();
  }
} catch {
  drawBoard();
  $("hint").textContent = "This browser cannot run the network. Try a recent browser with WebAssembly SIMD.";
}
