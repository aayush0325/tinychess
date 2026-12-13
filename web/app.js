const $ = id => document.getElementById(id);
const {Chess} = ChessJS;
const side = color => color === "w" ? "White" : "Black";
const pct = value => (100 * value).toFixed(1) + "%";
const board = $("board");
const dialog = $("settings");
const startFen = new Chess().fen();
const names = {p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king"};
const labels = {pieces: "Pieces only", attacks: "Attack features", rl: "RL"};
let net, result, base, game = new Chess(), human = "w", flipped = false, inspecting = false;
let selected, query = "e2", layer = 3, head = -1, muted = false, pending, request = 0;
let timeline = [], cursor = 0, initial = startFen, ready = false;
let replayLabel = "";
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
  const show = $("show-map").checked;
  const row = result ? attentionRow(result, query, layer, head) : Array(64).fill(0);
  const peak = Math.max(...row);
  row.forEach((v, i) => {
    const el = squares.get(squareName(i));
    el.firstChild.style.opacity = show && peak ? .94 * (v / peak) ** .82 : 0;
    el.classList.toggle("query", Boolean(show && result && squareName(i) === query));
    el.title = show && result ? `${query} to ${squareName(i)}: ${pct(v)}` : squareName(i);
  });
  const top = row.map((v, i) => ({v, i})).sort((a, b) => b.v - a.v).slice(0, 4);
  $("targets").innerHTML = result ? top.map(t =>
    `<span><b>${squareName(t.i)}</b> ${pct(t.v)}</span>`).join("") : "";
  $("layers").querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", i === layer));
}

function drawAnalysis() {
  $("moves").replaceChildren();
  $("timing").textContent = result ? `${result.ms.toFixed(1)} ms` : "";
  $("perspective").textContent = `${side(game.turn())}’s outlook`;
  const wdl = result?.wdl ?? [0, 0, 0];
  const rounded = wdl.map(v => Math.round(v * 100));
  rounded[wdl.indexOf(Math.max(...wdl))] += 100 - rounded.reduce((a, b) => a + b);
  $("wdl").textContent = result ? ["Win", "Draw", "Loss"].map((v, i) =>
    `${v} ${rounded[i]}%`).join("  ·  ") : "";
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
  $("prev").disabled = !cursor;
  $("forward").disabled = cursor === timeline.length;
  $("ply").textContent = cursor ? `${cursor} / ${timeline.length}` : "Start";
  const record = $("record");
  record.replaceChildren();
  if (!timeline.length) {
    record.innerHTML = '<p class="empty">No moves yet.</p>';
    record.append(button("Study a mate against Stockfish", studyMate, "text"));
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
    record.append(button(move.san, () => go(i + 1), i + 1 === cursor ? "current" : ""));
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
  const done = game.isGameOver();
  const robot = !inspecting && game.turn() !== human;
  $("status").textContent = status();
  $("play").setAttribute("aria-pressed", !inspecting);
  $("inspect-mode").setAttribute("aria-pressed", inspecting);
  $("hint").textContent = !ready ? "Loading the local model…" :
    done ? "Game over. Step back to inspect the position or start another game." :
    inspecting ? replayLabel || "Select a square to inspect it. Choose a candidate move to explore a new line." :
    robot ? "TinyChess is choosing a reply…" :
    `You play ${side(human)}. Select a piece, then its destination.`;
  base = ready && !done ? net.predict(game) : null;
  result = muted && base ? net.predict(game, 4 * layer + head) : base;
  if (result && !keepQuery) query = result.ranking[0].from;
  drawBoard();
  drawAnalysis();
  drawHistory();
  if (result && robot) pending = setTimeout(() => push(base.ranking[0]), 420);
}

function push(move) {
  replayLabel = "";
  const played = game.move(move);
  timeline.splice(cursor, timeline.length, played);
  cursor++;
  update();
}

function choose(name) {
  if (!ready || !result) return;
  if (inspecting) {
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
  $("dialog-title").textContent = title;
  $("dialog-body").replaceChildren();
  dialog.showModal();
}

async function loadModel() {
  const tag = $("model").value;
  const id = ++request;
  ready = false;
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
    ready = true;
    update({keepQuery: inspecting});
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
  replayLabel = `Game ${index + 1}: ${labels[tag]} as ${m.white ? "White" : "Black"} vs. Stockfish ${m.elo}.`;
  timeline = line;
  go(Math.min(ply, timeline.length));
  $("model").value = tag;
  loadModel();
}

function studyMate() {
  layer = 5;
  query = "h4";
  $("show-map").checked = true;
  replayGame("attacks", 132, 40);
}

function studyMiss() {
  query = "e4";
  restart("1k4r1/2q3r1/p6p/1p3p2/3PQ3/2P2B1P/PP3PPb/R4R1K w - - 0 25", null, true);
  $("model").value = "rl";
  loadModel();
}

function gamesDialog() {
  openDialog("Stockfish games");
  const body = $("dialog-body");
  body.innerHTML = `<p>Replay a recorded game, then switch checkpoints on any move.</p>
    <label>Model<select id="recorded-model"></select></label>
    <label>Stockfish setting<select id="level"></select></label>
    <label>Game<select id="game-list"></select></label>`;
  const tag = $("recorded-model"), level = $("level"), list = $("game-list");
  for (const name of Object.keys(matches)) tag.add(new Option(labels[name], name));
  tag.value = $("model").value;
  function filterGames() {
    list.replaceChildren();
    matches[tag.value].forEach((m, i) => {
      if (m.elo !== Number(level.value)) return;
      const outcome = {0:"Loss", 1:"Win", 0.5:"Draw"}[m.score] || "Unfinished";
      list.add(new Option(`${i+1}. ${m.book} · ${m.white ? "White" : "Black"} · ${outcome}`, i));
    });
  }
  function levels() {
    level.replaceChildren();
    for (const elo of new Set(matches[tag.value].map(m => m.elo))) level.add(new Option(elo, elo));
    filterGames();
  }
  tag.onchange = levels;
  level.onchange = filterGames;
  levels();
  body.append(button("Replay from the opening", () => replayGame(tag.value, Number(list.value), 6), "primary"));
  body.append(button("Study the missed mate after RL", studyMiss));
}

$("model").onchange = loadModel;
$("play").onclick = () => { inspecting = false; muted = false; update(); };
$("inspect-mode").onclick = () => { inspecting = true; $("show-map").checked = true; update({keepQuery:true}); };
$("flip").onclick = () => { flipped = !flipped; orient(); };
$("prev").onclick = () => go(cursor - 1);
$("forward").onclick = () => go(cursor + 1);
$("show-map").onchange = drawMap;
$("head").onchange = () => {
  head = Number($("head").value);
  muted = false;
  update({keepQuery:true});
};
$("mute").onclick = () => { inspecting = true; muted = !muted; update({keepQuery:true}); };
for (let i = 0; i < 6; ++i) {
  $("layers").append(button(i + 1, () => {
    layer = i;
    if (muted) update({keepQuery:true});
    else drawMap();
  }));
}
$("new").onclick = () => {
  openDialog("Play as");
  for (const color of ["w", "b"]) $("dialog-body").append(
    button(side(color), () => restart(startFen, color, false)));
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
createBoard();
try {
  net = new Network();
  const study = new URLSearchParams(location.search).get("study");
  if (study === "mate") studyMate();
  else if (study === "miss") studyMiss();
  else loadModel();
} catch {
  drawBoard();
  $("hint").textContent = "This browser cannot run the network. Try a recent browser with WebAssembly SIMD.";
}
