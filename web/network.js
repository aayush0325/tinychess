// The wasm module consumes the same 64 × 28 input as the PyTorch network.
const weights = {};
const files = "abcdefgh";
const squareName = i => files[i % 8] + (1 + (i >> 3));
const squareIndex = name => files.indexOf(name[0]) + 8 * (Number(name[1]) - 1);
const decode = text => Uint8Array.fromBase64
  ? Uint8Array.fromBase64(text)
  : Uint8Array.from(atob(text), c => c.charCodeAt(0));

function encodeBoard(game, attacks, dest) {
  dest.fill(0);
  const mover = game.turn();
  const flip = mover === "w" ? 0 : 56;
  const [, , castle, ep] = game.fen().split(" ");
  const rooks = {h1: "K", a1: "Q", h8: "k", a8: "q"};
  for (let i = 0; i < 64; i++) {
    const name = squareName(i);
    const offset = 28 * (i ^ flip);
    const piece = game.get(name);
    let occupant = name === ep ? 15 : 0;
    if (piece) {
      const ours = mover === piece.color;
      occupant = 1 + "pnbrqk".indexOf(piece.type) + (ours ? 0 : 6);
      if (rooks[name] && castle.includes(rooks[name])) occupant = ours ? 13 : 14;
    }
    dest[offset + occupant] = 1;
    if (attacks) {
      for (const color of ["w", "b"]) {
        for (const from of game.attackers(name, color)) {
          const type = "pnbrqk".indexOf(game.get(from).type);
          dest[offset + 16 + type + (color === mover ? 0 : 6)] = 1;
        }
      }
    }
  }
}

function moveId(move, flip) {
  const src = squareIndex(move.from) ^ flip;
  let dst = squareIndex(move.to) ^ flip;
  if (move.promotion && move.promotion !== "q")
    dst = 64 + 8 * "nbr".indexOf(move.promotion) + dst % 8;
  return src * 88 + dst;
}

function softmax(scores) {
  const peak = Math.max(...scores);
  const exp = scores.map(s => Math.exp(s - peak));
  const total = exp.reduce((a, b) => a + b, 0);
  return exp.map(v => v / total);
}

class Network {
  copy(name, data) {
    const bytes = decode(data);
    new Uint8Array(this.net.memory.buffer, this.net[name].value, bytes.length).set(bytes);
  }

  floats(name, size) {
    return new Float32Array(this.net.memory.buffer, this.net[name].value, size);
  }

  select(tag) {
    if (tag !== this.tag) {
      const {width, heads, layers, count, weights: data} = weights[tag];
      if (!this.net || width !== this.width) {
        const module = new WebAssembly.Module(decode(assets.wasm[width]));
        this.net = new WebAssembly.Instance(module, {env: {expf: Math.exp}}).exports;
        this.copy("rotary", assets.rotation);
      }
      this.copy("params", data);
      Object.assign(this, {width, heads, layers, count});
      this.tag = tag;
    }
  }

  // Probe the last forward pass with the final policy decoder at any earlier depth.
  lens({ranking, flip}, depth) {
    this.net.readout(depth);
    const policy = this.floats("policy", 64 * 88);
    const probs = softmax(ranking.map(m => policy[moveId(m, flip)]));
    const p = Math.max(...probs);
    return {move: ranking[probs.indexOf(p)], p};
  }

  channel({flip}, depth, index) {
    this.net.channel(depth, index);
    const values = this.floats("activation", 64);
    return Array.from({length:64}, (_, i) => values[i ^ flip]);
  }

  // Match the held-out study: exactly two opposing knights, exactly one
  // geometrically attacking the query. Source and destination are mover-oriented.
  knightKeys(game, flip, other) {
    const enemy = game.turn() === "w" ? "b" : "w";
    const keys = game.findPiece({type:"n", color:enemy});
    const drops = new Uint8Array(this.net.memory.buffer, this.net.drops.value, 64);
    drops.fill(64);
    if (keys.length !== 2) return;
    for (let i = 0; i < 64; ++i) {
      const attackers = game.attackers(squareName(i), enemy);
      const [a, b] = keys.map(k => attackers.includes(k));
      if (a === b) continue;
      const attacker = a ? 0 : 1;
      drops[i ^ flip] = squareIndex(keys[other ? 1 - attacker : attacker]) ^ flip;
    }
  }

  predict(game, muted = -1, knightCut = 0) {
    const flip = game.turn() === "w" ? 0 : 56;
    const moves = game.moves({verbose: true});
    encodeBoard(game, weights[this.tag].attacks, this.floats("input", 64 * 28));
    let edited = -1;
    if (knightCut) {
      const pair = research.models[this.tag].twins.knight;
      edited = (pair.layer - 1) * this.heads + pair.head - 1;
      this.knightKeys(game, flip, knightCut === 2);
    }
    const start = performance.now();
    if (this.net.infer(muted, edited) !== this.count) throw new Error("Incompatible weights");
    const ms = performance.now() - start;
    const policy = this.floats("policy", 64 * 88);
    const probs = softmax(moves.map(m => policy[moveId(m, flip)]));
    const ranking = moves.map((m, i) => ({...m, p: probs[i]})).sort((a, b) => b.p - a.p);
    const wdl = softmax(Array.from(this.floats("outcome", 3)));
    // Copy so inspecting the last move survives a subsequent prediction.
    const maps = this.floats("attention", this.layers * this.heads * 64 * 64).slice();
    return {ranking, ms, wdl, maps, flip, heads: this.heads};
  }
}

function attentionRow(result, query, layer, head) {
  const {maps, flip} = result;
  const src = squareIndex(query) ^ flip;
  const heads = head === -1 ? [...Array(result.heads).keys()] : [head];
  return Array.from({length: 64}, (_, i) => {
    const key = i ^ flip;
    let weight = 0;
    for (const h of heads)
      weight += maps[((layer * result.heads + h) * 64 + src) * 64 + key];
    return weight / heads.length;
  });
}
