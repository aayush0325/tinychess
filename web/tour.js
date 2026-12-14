// A modal spotlight over the real board. Use a temporary position so a live game,
// puzzle, replay or head intervention can be restored exactly on exit.
const tour = $("tour");
const guide = $("guide");
const tourTabs = $("tour-tabs");
let tourIndex = 0, savedBoard;
const topics = [
  ["Board", ".frame", "Play a position",
    () => "White can mate in one against Stockfish. In Play, select a piece and its destination. In Inspect, choose a square to see its attention. Your board returns after the tour."],
  ["Models", ".model-line", "Change the player",
    () => `${labels[net.tag]} has ${(net.count / 1e6).toFixed(2)}M parameters. Pieces learns attacks from the board. Attacks gets them as inputs. Medium is larger. The student imitates Stockfish, while RL uses engine rewards. Switch to compare on this position.`],
  ["Moves", "#moves", "Read the move ranking",
    () => `${result.ranking[0].san} leads at ${pct(result.ranking[0].p)}. The bars show probabilities among all legal moves. The model plays its top choice without search. Select a candidate in Inspect to explore that line.`],
  ["Outlook", "#outlook", "Whose win probability?",
    () => `The model estimates ${pct(result.wdl[0])} for a White win in human play. The middle segment shows draws and the dark segment shows losses. The perspective flips each turn. This prediction is separate from the move ranking.`],
  ["Map", ".frame", "Follow the queen on h4",
    () => "The outline marks h4. Stronger violet means more attention from the queen’s square. Compare h7 with h8: the network can read from one square and move to another."],
  ["Heads", ".attention", "Mute one attention head",
    () => `Each of ${net.layers} layers has ${net.heads} heads. “Mute this head” reruns the network without the selected head. Compare the top move before and after. Hidden channels show one internal value per square.`],
  ["Trace", "#lens", "Watch a move take shape",
    () => "These are the moves the final decoder would choose at earlier layers. Only the last row decides play. Select a row to inspect its attention."],
  ["Results", "#results .row", "Test the evidence",
    () => "Compare matches, move prediction, tactics and learned features. In Games, replay any of 1,920 matches or try “Which knight attacks?” Open Puzzles to solve a line. Study has the formulas and worked examples."],
];

function positionGuide() {
  if (!tour.open) return;
  const target = document.querySelector(topics[tourIndex][1]);
  const width = document.documentElement.clientWidth;
  const height = window.innerHeight;
  const pad = 12;
  const w = guide.offsetWidth, h = guide.offsetHeight;
  const isBoard = target.matches(".frame");
  if (isBoard) target.style.removeProperty("max-width");
  const space = target.getBoundingClientRect();
  const sideSpace = Math.max(space.left, width - space.right) >= w + 3 * pad;
  if (isBoard) {
    const room = height - (sideSpace ? 2 * pad : h + 4 * pad);
    target.style.maxWidth = `${Math.max(140, room)}px`;
  }
  const original = target.getBoundingClientRect();
  const below = !sideSpace && (original.top + scrollY < h + 3 * pad ||
    original.top + scrollY < document.documentElement.scrollHeight / 2);
  const available = sideSpace ? height : height - h - 2 * pad;
  const y = (sideSpace || below ? 0 : h + 2 * pad) + Math.max(pad, (available - original.height) / 2);
  window.scrollTo(0, scrollY + original.top - y);
  const rect = target.getBoundingClientRect();
  const area = $("spotlight");
  Object.assign(area.style, {
    top: `${rect.top - 5}px`, left: `${rect.left - 5}px`,
    width: `${rect.width + 10}px`, height: `${rect.height + 10}px`,
  });
  const left = sideSpace ? (rect.left > width - rect.right ? rect.left - w - 2 * pad : rect.right + 2 * pad)
    : (width - w) / 2;
  const top = sideSpace ? rect.top + (rect.height - h) / 2 :
    below ? rect.bottom + 2 * pad : rect.top - h - 2 * pad;
  guide.style.left = `${Math.max(pad, Math.min(width - w - pad, left))}px`;
  guide.style.top = `${Math.max(pad, Math.min(height - h - pad, top))}px`;
}

function showTopic(index) {
  tourIndex = index;
  const [, , title, copy] = topics[index];
  head = index === 5 ? 0 : -1;
  layer = index === 5 ? 0 : net.layers - 1;
  $("head").value = head;
  $("show-map").checked = index >= 4;
  $("lens").open = index === 6;
  drawMap();
  drawAnalysis();
  $("tour-title").textContent = title;
  $("tour-copy").textContent = copy();
  $("tour-index").textContent = `Site tour · ${index + 1} of ${topics.length}`;
  $("tour-back").disabled = !index;
  $("tour-next").textContent = index === topics.length - 1 ? "Finish" : "Next";
  $("tour-panel").setAttribute("aria-labelledby", `topic-${index}`);
  [...tourTabs.children].forEach((tab, i) => {
    tab.setAttribute("aria-selected", i === index);
    tab.tabIndex = i === index ? 0 : -1;
  });
  guide.scrollTop = 0;
  positionGuide();
}

function startTour() {
  if (!ready || tour.open || dialog.open) return;
  clearTimeout(pending);
  savedBoard = {game, initial, human, inspecting, flipped, selected, query, layer, head, muted,
    timeline, cursor, replayLabel, solving, puzzle, duel, channels, knightCut, overlay:$("show-map").checked, lens:$("lens").open,
    scroll:scrollY};
  const replay = new Chess();
  const moves = matches.attacks[132].moves.map(uci => replay.move(uci));
  restart(startFen, "w", true);
  timeline = moves;
  go(40);
  query = "h4";
  tour.showModal();
  showTopic(0);
  document.fonts.ready.then(positionGuide);
}

tour.onclose = () => {
  const before = savedBoard;
  document.querySelector(".frame").style.removeProperty("max-width");
  ({game, initial, human, inspecting, flipped, query, layer, head, muted,
    timeline, cursor, replayLabel, solving, puzzle, duel, channels, knightCut} = before);
  $("show-map").checked = before.overlay;
  $("lens").open = before.lens;
  $("head").value = head;
  orient();
  update({keepQuery:true});
  selected = before.selected;
  drawBoard();
  window.scrollTo(0, before.scroll);
  try { localStorage.setItem("tinychess-tour-v2", "seen"); } catch { /* Offline storage may be disabled. */ }
};

topics.forEach(([text], i) => {
  const tab = button(text, () => showTopic(i));
  tab.setAttribute("role", "tab");
  tab.setAttribute("aria-controls", "tour-panel");
  tab.id = `topic-${i}`;
  tourTabs.append(tab);
});
tour.onkeydown = event => {
  if (!["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown", "Home", "End"].includes(event.key)) return;
  event.preventDefault();
  const delta = {ArrowRight:1, ArrowLeft:-1, ArrowUp:-4, ArrowDown:4};
  const n = topics.length;
  showTopic(event.key === "Home" ? 0 : event.key === "End" ? n-1 : (n + tourIndex + delta[event.key]) % n);
  tourTabs.children[tourIndex].focus();
};
$("tour-start").onclick = startTour;
$("tour-skip").onclick = () => tour.close();
$("tour-next").onclick = () => tourIndex === topics.length-1 ? tour.close() : showTopic(tourIndex+1);
$("tour-back").onclick = () => showTopic(tourIndex-1);
window.addEventListener("resize", positionGuide);

function firstVisit() {
  if (new URLSearchParams(location.search).get("tour") === "1") return startTour();
  if (location.search || location.hash || location.protocol === "file:") return;
  try {
    if (!localStorage.getItem("tinychess-tour-v2") && !cursor && initial === startFen) startTour();
  } catch { /* The Tour button remains available. */ }
}
if (ready) firstVisit();
else document.addEventListener("model-ready", firstVisit, {once:true});
