// Runs a kilochess model file in plain JavaScript, with no libraries.
//
// This is the same model as kilochess/model.py, written out by hand so a web
// page can run it. It must pick the same move as the Python version on every
// board: web/check.mjs tests that.
//
// Input is the board as the side to move sees it (see kilochess/encoding.py):
//   squares  64 numbers, 0 empty, 1-6 own P N B R Q K, 7-12 their P N B R Q K
//   castling 4 numbers, 0 or 1 (own king side, own queen side, their king side, their queen side)
//   ep       the en passant file 0-7, or 8 for none

const RELATIONS = 10;

function halfToFloat(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * 2 ** (exp - 15) * (1 + frac / 1024);
}

// The weights in the order the Python model stores them, as [name, rows, cols, bits].
function layout(cfg) {
  const d = cfg.dim, heads = cfg.dim / cfg.head_dim, p = cfg.passes;
  const list = [
    ["piece", 13, d, 8],
    ["square", 64, d, 8],
    ["castling", 4, d, 8],
    ["ep", 8, d, 8],
  ];
  for (let l = 0; l < cfg.layers; l++) {
    list.push(
      [`${l}.norm1`, p, d, 8],
      [`${l}.qkv`, 3 * d, d, 4],
      [`${l}.q_norm`, p, cfg.head_dim, 8],
      [`${l}.k_norm`, p, cfg.head_dim, 8],
      [`${l}.offsets`, heads, 15 * 15, 8],
      [`${l}.links`, heads, RELATIONS * cfg.head_dim, 8],
      [`${l}.out`, d, d, 4],
      [`${l}.norm2`, p, d, 8],
      [`${l}.up`, 2 * cfg.hidden, d, 4],
      [`${l}.down`, d, cfg.hidden, 4],
    );
  }
  list.push(
    ["norm", 1, d, 8],
    ["move_from", cfg.move_dim, d, 8],
    ["move_to", cfg.move_dim, d, 8],
    ["value1", cfg.value_dim, d, 8],
    ["value2", cfg.value_hidden, 64 * cfg.value_dim, 8],
    ["value3", 1, cfg.value_hidden, 8],
  );
  return list;
}

// Read a .kilo file (an ArrayBuffer). Returns { cfg, w }, where w maps each name
// to a Float32Array of rows * cols numbers, row after row.
export function loadModel(buffer) {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== "KILO") throw new Error("not a kilochess model file");
  const headerEnd = 8 + view.getUint32(4, true);
  const cfg = {
    head_dim: 8, move_dim: 32, value_dim: 2, value_hidden: 32,
    ...JSON.parse(new TextDecoder().decode(bytes.subarray(8, headerEnd))),
  };
  let at = headerEnd;
  const w = {};
  for (const [name, rows, cols, bits] of layout(cfg)) {
    const steps = [];
    for (let r = 0; r < rows; r++, at += 2) steps.push(halfToFloat(view.getUint16(at, true)));
    const n = rows * cols;
    const values = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let q;
      if (bits === 4) {
        const byte = bytes[at + (i >> 1)];
        q = i & 1 ? byte >> 4 : byte & 15;
        if (q > 7) q -= 16;
      } else {
        q = (bytes[at + i] << 24) >> 24; // signed byte
      }
      values[i] = Math.fround(q * steps[Math.floor(i / cols)]);
    }
    at += bits === 4 ? (n + 1) >> 1 : n;
    w[name] = values;
  }
  if (at !== bytes.length) throw new Error("file does not match its config");
  return { cfg, w };
}

// Constant tables for an empty board, like geometry() in kilochess/relations.py.
const GEO = (() => {
  const line = new Uint8Array(4096), diagonal = new Uint8Array(4096);
  const knight = new Uint8Array(4096), king = new Uint8Array(4096);
  const pawn = new Uint8Array(4096), theirPawn = new Uint8Array(4096);
  const offset = new Uint16Array(4096);
  const between = []; // between[i * 64 + j]: the squares strictly between i and j, or null
  for (let i = 0; i < 64; i++) {
    for (let j = 0; j < 64; j++) {
      const k = i * 64 + j;
      const up = (j >> 3) - (i >> 3), right = (j & 7) - (i & 7);
      const far = Math.max(Math.abs(up), Math.abs(right));
      line[k] = (up === 0 || right === 0) && far > 0 ? 1 : 0;
      diagonal[k] = Math.abs(up) === Math.abs(right) && far > 0 ? 1 : 0;
      knight[k] = Math.abs(up * right) === 2 ? 1 : 0;
      king[k] = far === 1 ? 1 : 0;
      pawn[k] = up === 1 && Math.abs(right) === 1 ? 1 : 0;
      theirPawn[k] = up === -1 && Math.abs(right) === 1 ? 1 : 0;
      offset[k] = (up + 7) * 15 + right + 7;
      if (line[k] || diagonal[k]) {
        const step = (j - i) / far, list = [];
        for (let s = 1; s < far; s++) list.push(i + step * s);
        between.push(list);
      } else between.push(null);
    }
  }
  return { line, diagonal, knight, king, pawn, theirPawn, offset, between };
})();

// Which squares see and attack each other: rel[(r * 64 + i) * 64 + j] is 1 when
// relation r holds from square i to square j. Same order as NAMES in relations.py.
export function relations(squares) {
  const g = GEO, rel = new Uint8Array(RELATIONS * 4096);
  const set = (r, i, j) => { rel[(r * 64 + i) * 64 + j] = 1; };
  const attacks = new Uint8Array(4096);
  for (let i = 0; i < 64; i++) {
    const p = squares[i];
    for (let j = 0; j < 64; j++) {
      const k = i * 64 + j;
      let own = 0, their = 0;
      if (g.between[k]) {
        for (const s of g.between[k]) {
          const t = squares[s];
          if (t >= 1 && t <= 6) own++;
          else if (t >= 7) their++;
        }
      }
      const total = own + their, clear = total === 0;
      const line = g.line[k] && clear, diagonal = g.diagonal[k] && clear;
      if (line) set(0, i, j);
      if (diagonal) set(1, i, j);
      if (g.line[k] && total === 1 && own === 1) set(2, i, j);
      if (g.line[k] && total === 1 && their === 1) set(3, i, j);
      if (g.diagonal[k] && total === 1 && own === 1) set(4, i, j);
      if (g.diagonal[k] && total === 1 && their === 1) set(5, i, j);
      if (g.knight[k]) set(6, i, j);
      if (g.king[k]) set(7, i, j);
      attacks[k] =
        (p === 1 && g.pawn[k]) ||
        (p === 7 && g.theirPawn[k]) ||
        ((p === 2 || p === 8) && g.knight[k]) ||
        ((p === 3 || p === 9 || p === 5 || p === 11) && diagonal) ||
        ((p === 4 || p === 10 || p === 5 || p === 11) && line) ||
        ((p === 6 || p === 12) && g.king[k])
          ? 1 : 0;
    }
  }
  for (let i = 0; i < 64; i++) {
    for (let j = 0; j < 64; j++) {
      if (attacks[i * 64 + j]) set(8, i, j);
      if (attacks[j * 64 + i]) set(9, i, j);
    }
  }
  return rel;
}

// Scale each row of n numbers to unit size, then by scale[n0 ...], like F.rms_norm.
function rmsNorm(x, rows, n, scale, scaleAt) {
  const out = new Float64Array(rows * n);
  for (let r = 0; r < rows; r++) {
    let sum = 0;
    for (let c = 0; c < n; c++) sum += x[r * n + c] ** 2;
    const inv = 1 / Math.sqrt(sum / n + 1e-5);
    for (let c = 0; c < n; c++) out[r * n + c] = x[r * n + c] * inv * scale[scaleAt + c];
  }
  return out;
}

// x (rows by inN) times the transpose of weight (outN by inN), like F.linear.
function linear(x, rows, inN, weight, outN) {
  const out = new Float64Array(rows * outN);
  for (let r = 0; r < rows; r++) {
    for (let o = 0; o < outN; o++) {
      let sum = 0;
      for (let c = 0; c < inN; c++) sum += x[r * inN + c] * weight[o * inN + c];
      out[r * outN + o] = sum;
    }
  }
  return out;
}

const silu = (v) => v / (1 + Math.exp(-v));

// Abramowitz and Stegun 7.1.26 is too rough here, so use a series and a
// continued fraction, which agree with the exact erf to about 1e-15.
function erf(x) {
  const a = Math.abs(x);
  let result;
  if (a < 2.5) {
    let term = a, sum = a;
    for (let n = 1; n < 60; n++) {
      term *= (-a * a) / n;
      sum += term / (2 * n + 1);
    }
    result = (2 / Math.sqrt(Math.PI)) * sum;
  } else {
    let f = 0;
    for (let n = 60; n >= 1; n--) f = n / 2 / (a + f);
    result = 1 - Math.exp(-a * a) / Math.sqrt(Math.PI) / (a + f);
  }
  return x < 0 ? -result : result;
}
const gelu = (v) => 0.5 * v * (1 + erf(v / Math.SQRT2));

function layer(model, l, x, rel, n) {
  const { cfg, w } = model;
  const d = cfg.dim, hd = cfg.head_dim, heads = d / hd, hidden = cfg.hidden;
  const qkv = linear(rmsNorm(x, 64, d, w[`${l}.norm1`], n * d), 64, d, w[`${l}.qkv`], 3 * d);
  // q, k, v for each head and square, normalized per head like q_norm and k_norm
  const part = (which, norm) => {
    const out = [];
    for (let h = 0; h < heads; h++) {
      const m = new Float64Array(64 * hd);
      for (let i = 0; i < 64; i++)
        for (let c = 0; c < hd; c++) m[i * hd + c] = qkv[i * 3 * d + which * d + h * hd + c];
      out.push(norm ? rmsNorm(m, 64, hd, w[`${l}.${norm}`], n * hd) : m);
    }
    return out;
  };
  const q = part(0, "q_norm"), k = part(1, "k_norm"), v = part(2, null);
  const links = w[`${l}.links`], offsets = w[`${l}.offsets`];
  const attn = new Float64Array(64 * d);
  const scale = hd ** -0.5;
  const care = new Float64Array(RELATIONS), scores = new Float64Array(64);
  for (let h = 0; h < heads; h++) {
    for (let i = 0; i < 64; i++) {
      // how much square i's query cares about each kind of link
      for (let r = 0; r < RELATIONS; r++) {
        let sum = 0;
        for (let c = 0; c < hd; c++) sum += q[h][i * hd + c] * links[(h * RELATIONS + r) * hd + c];
        care[r] = sum;
      }
      let top = -Infinity;
      for (let j = 0; j < 64; j++) {
        let dot = 0, bias = 0;
        for (let c = 0; c < hd; c++) dot += q[h][i * hd + c] * k[h][j * hd + c];
        for (let r = 0; r < RELATIONS; r++) if (rel[(r * 64 + i) * 64 + j]) bias += care[r];
        const s = dot * scale + bias * scale + offsets[h * 225 + GEO.offset[i * 64 + j]];
        scores[j] = s;
        if (s > top) top = s;
      }
      let total = 0;
      for (let j = 0; j < 64; j++) total += scores[j] = Math.exp(scores[j] - top);
      for (let c = 0; c < hd; c++) {
        let sum = 0;
        for (let j = 0; j < 64; j++) sum += scores[j] * v[h][j * hd + c];
        attn[i * d + h * hd + c] = sum / total;
      }
    }
  }
  const out = linear(attn, 64, d, w[`${l}.out`], d);
  for (let i = 0; i < 64 * d; i++) x[i] += out[i];
  const up = linear(rmsNorm(x, 64, d, w[`${l}.norm2`], n * d), 64, d, w[`${l}.up`], 2 * hidden);
  const mid = new Float64Array(64 * hidden);
  for (let i = 0; i < 64; i++)
    for (let c = 0; c < hidden; c++)
      mid[i * hidden + c] = silu(up[i * 2 * hidden + c]) * up[i * 2 * hidden + hidden + c];
  const down = linear(mid, 64, hidden, w[`${l}.down`], d);
  for (let i = 0; i < 64 * d; i++) x[i] += down[i];
}

// One look at the board. Returns { moves, win }: a score for every from * 64 + to
// move (Float64Array of 4096) and the side to move's winning chances (0 to 1).
export function evaluate(model, squares, castling, ep) {
  const { cfg, w } = model;
  const d = cfg.dim;
  const x = new Float64Array(64 * d);
  for (let i = 0; i < 64; i++) {
    for (let c = 0; c < d; c++) {
      let v = w.piece[squares[i] * d + c] + w.square[i * d + c];
      for (let f = 0; f < 4; f++) if (castling[f]) v += w.castling[f * d + c];
      if (ep < 8) v += w.ep[ep * d + c];
      x[i * d + c] = v;
    }
  }
  const rel = relations(squares);
  for (let n = 0; n < cfg.passes; n++) for (let l = 0; l < cfg.layers; l++) layer(model, l, x, rel, n);

  const y = rmsNorm(x, 64, d, w.norm, 0);
  const start = linear(y, 64, d, w.move_from, cfg.move_dim);
  const end = linear(y, 64, d, w.move_to, cfg.move_dim);
  const moves = new Float64Array(4096), md = cfg.move_dim;
  for (let i = 0; i < 64; i++) {
    for (let j = 0; j < 64; j++) {
      let sum = 0;
      for (let c = 0; c < md; c++) sum += start[i * md + c] * end[j * md + c];
      moves[i * 64 + j] = sum * md ** -0.5;
    }
  }
  const v1 = linear(y, 64, d, w.value1, cfg.value_dim).map(gelu);
  const v2 = linear(v1, 1, 64 * cfg.value_dim, w.value2, cfg.value_hidden).map(gelu);
  const v3 = linear(v2, 1, cfg.value_hidden, w.value3, 1)[0];
  return { moves, win: 1 / (1 + Math.exp(-v3)) };
}
