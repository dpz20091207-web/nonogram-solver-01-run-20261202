import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// A line (row or column): its clue blocks and the grid cells it covers.
function compileLine(clue, idx) {
  return { clue, idx, n: idx.length, k: clue.length };
}

// Scratch reused by every line solve: prefix/suffix placement tables and
// prefix counts of known-filled / known-empty cells along the line.
const P = new Uint8Array(40 * 72);
const S = new Uint8Array(40 * 72);
const prefF = new Int32Array(72);
const prefE = new Int32Array(72);
const diff = new Int32Array(72);
const dotOkA = new Uint8Array(72);
let work = 0;

// Solve one line exactly. P[b][i]: the first b blocks fit in the first i
// cells. S[b][i]: blocks b.. fit in cells i... A cell can be filled iff some
// feasibly-placed block covers it, and empty iff the blocks split around it.
// Returns -1 on contradiction, else flat [cellIndex, value, ...] forced cells
// (or null when nothing is forced).
function solveLine(grid, line) {
  work++;
  const clue = line.clue, idx = line.idx, n = line.n, k = line.k;
  const st = n + 1;
  prefF[0] = 0; prefE[0] = 0;
  for (let i = 0; i < n; i++) {
    const v = grid[idx[i]];
    prefF[i + 1] = prefF[i] + (v === 1 ? 1 : 0);
    prefE[i + 1] = prefE[i] + (v === -1 ? 1 : 0);
    dotOkA[i] = v !== 1 ? 1 : 0;
  }
  for (let i = 0; i <= n; i++) P[i] = prefF[i] === 0 ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const len = clue[b - 1], base = b * st, prev = (b - 1) * st;
    P[base] = 0;
    for (let i = 1; i <= n; i++) {
      let ok = dotOkA[i - 1] && P[base + i - 1];
      if (!ok && i >= len && prefE[i] - prefE[i - len] === 0) {
        const s0 = i - len;
        ok = s0 === 0 ? b === 1 : dotOkA[s0 - 1] && P[prev + s0 - 1];
      }
      P[base + i] = ok ? 1 : 0;
    }
  }
  if (!P[k * st + n]) return -1;
  for (let i = 0; i <= n; i++) S[k * st + i] = prefF[n] - prefF[i] === 0 ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const len = clue[b], base = b * st, next = (b + 1) * st;
    S[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let ok = dotOkA[i] && S[base + i + 1];
      if (!ok && i + len <= n && prefE[i + len] - prefE[i] === 0) {
        const e = i + len;
        ok = e === n ? b === k - 1 : dotOkA[e] && S[next + e + 1];
      }
      S[base + i] = ok ? 1 : 0;
    }
  }
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    for (let s0 = 0; s0 + len <= n; s0++) {
      if (prefE[s0 + len] - prefE[s0] !== 0) continue;
      const left = s0 === 0 ? b === 0 : dotOkA[s0 - 1] && P[b * st + s0 - 1];
      if (!left) continue;
      const e = s0 + len;
      const right = e === n ? b === k - 1 : dotOkA[e] && S[(b + 1) * st + e + 1];
      if (right) { diff[s0]++; diff[e]--; }
    }
  }
  let forced = null, cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diff[i];
    const ci = idx[i];
    if (grid[ci] !== 0) continue;
    const canH = cover > 0;
    let canD = false;
    if (dotOkA[i]) {
      for (let b = 0; b <= k; b++) if (P[b * st + i] && S[b * st + i + 1]) { canD = true; break; }
    }
    if (!canH && !canD) return -1;
    if (canH !== canD) (forced ??= []).push(ci, canH ? 1 : -1);
  }
  return forced;
}

function makePuzzle(W, H, rowClues, colClues) {
  const lines = [];
  for (let y = 0; y < H; y++) {
    const idx = new Int32Array(W);
    for (let x = 0; x < W; x++) idx[x] = y * W + x;
    lines.push(compileLine(rowClues[y], idx));
  }
  for (let x = 0; x < W; x++) {
    const idx = new Int32Array(H);
    for (let y = 0; y < H; y++) idx[y] = y * W + x;
    lines.push(compileLine(colClues[x], idx));
  }
  let fill = 0;
  for (const c of rowClues) for (const v of c) fill += v;
  return {
    W, H, lines, density: fill / (W * H),
    grid: new Int8Array(W * H),
    rowU: new Int32Array(H).fill(W),
    colU: new Int32Array(W).fill(H),
    trail: new Int32Array(W * H),
    trailTop: 0,
    unknown: W * H,
    msgR: new Float64Array(W * H),
    msgC: new Float64Array(W * H),
    useBelief: false,
    bpStep: 0.5,
    belief: new Float64Array(W * H),
  };
}

function setCell(p, ci, v) {
  p.grid[ci] = v;
  p.trail[p.trailTop++] = ci;
  p.rowU[(ci / p.W) | 0]--;
  p.colU[ci % p.W]--;
  p.unknown--;
}

function undo(p, checkpoint) {
  while (p.trailTop > checkpoint) {
    const ci = p.trail[--p.trailTop];
    p.grid[ci] = 0;
    p.rowU[(ci / p.W) | 0]++;
    p.colU[ci % p.W]++;
    p.unknown++;
  }
}

// Propagate forced cells from the queued lines. False on contradiction
// (caller undoes to its checkpoint).
function propagate(p, queue) {
  const inQ = new Uint8Array(p.lines.length);
  for (const l of queue) inQ[l] = 1;
  let head = 0;
  while (head < queue.length) {
    const li = queue[head++];
    inQ[li] = 0;
    const forced = solveLine(p.grid, p.lines[li]);
    if (forced === -1) return false;
    if (!forced) continue;
    for (let j = 0; j < forced.length; j += 2) {
      const ci = forced[j];
      setCell(p, ci, forced[j + 1]);
      const perp = li < p.H ? p.H + (ci % p.W) : (ci / p.W) | 0;
      if (!inQ[perp]) { inQ[perp] = 1; queue.push(perp); }
    }
  }
  return true;
}


// ---- Belief propagation -------------------------------------------------
// On the big sparse grids line solving alone forces almost nothing, so we
// run BP between row and column factors: each line, given the other
// direction's per-cell log-odds, returns exact marginal log-odds for its
// cells (weighted placement counting, the counting analogue of solveLine).
const FC = new Float64Array(40 * 72);
const SC = new Float64Array(40 * 72);
const prefU = new Float64Array(72);
const diffF = new Float64Array(72);
const uArr = new Float64Array(72);

function logadd(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

// Update ownMsg along one line from inMsg (the perpendicular messages).
function bpLine(p, line, inMsg, ownMsg) {
  work += 6;
  const clue = line.clue, idx = line.idx, n = line.n, k = line.k, st = n + 1;
  prefF[0] = 0; prefE[0] = 0; prefU[0] = 0;
  for (let i = 0; i < n; i++) {
    const ci = idx[i], v = p.grid[ci];
    prefF[i + 1] = prefF[i] + (v === 1 ? 1 : 0);
    prefE[i + 1] = prefE[i] + (v === -1 ? 1 : 0);
    uArr[i] = inMsg[ci];
    prefU[i + 1] = prefU[i] + uArr[i];
    dotOkA[i] = v !== 1 ? 1 : 0;
  }
  for (let i = 0; i <= n; i++) FC[i] = prefF[i] === 0 ? 0 : -Infinity;
  for (let b = 1; b <= k; b++) {
    const len = clue[b - 1], base = b * st, prev = (b - 1) * st;
    FC[base] = -Infinity;
    for (let i = 1; i <= n; i++) {
      let v = dotOkA[i - 1] ? FC[base + i - 1] : -Infinity;
      if (i >= len && prefE[i] - prefE[i - len] === 0) {
        const s0 = i - len;
        const left = s0 === 0 ? (b === 1 ? 0 : -Infinity) : dotOkA[s0 - 1] ? FC[prev + s0 - 1] : -Infinity;
        v = logadd(v, left + prefU[i] - prefU[s0]);
      }
      FC[base + i] = v;
    }
  }
  const total = FC[k * st + n];
  if (total === -Infinity) return false;
  for (let i = 0; i <= n; i++) SC[k * st + i] = prefF[n] - prefF[i] === 0 ? 0 : -Infinity;
  for (let b = k - 1; b >= 0; b--) {
    const len = clue[b], base = b * st, next = (b + 1) * st;
    SC[base + n] = -Infinity;
    for (let i = n - 1; i >= 0; i--) {
      let v = dotOkA[i] ? SC[base + i + 1] : -Infinity;
      if (i + len <= n && prefE[i + len] - prefE[i] === 0) {
        const e = i + len;
        const right = e === n ? (b === k - 1 ? 0 : -Infinity) : dotOkA[e] ? SC[next + e + 1] : -Infinity;
        v = logadd(v, prefU[e] - prefU[i] + right);
      }
      SC[base + i] = v;
    }
  }
  diffF.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    for (let s0 = 0; s0 + len <= n; s0++) {
      if (prefE[s0 + len] - prefE[s0] !== 0) continue;
      const left = s0 === 0 ? (b === 0 ? 0 : -Infinity) : dotOkA[s0 - 1] ? FC[b * st + s0 - 1] : -Infinity;
      if (left === -Infinity) continue;
      const e = s0 + len;
      const right = e === n ? (b === k - 1 ? 0 : -Infinity) : dotOkA[e] ? SC[(b + 1) * st + e + 1] : -Infinity;
      if (right === -Infinity) continue;
      const pr = Math.exp(left + prefU[e] - prefU[s0] + right - total);
      diffF[s0] += pr;
      diffF[e] -= pr;
    }
  }
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diffF[i];
    const ci = idx[i];
    if (p.grid[ci] !== 0) continue;
    const pc = cover < 1e-9 ? 1e-9 : cover > 1 - 1e-9 ? 1 - 1e-9 : cover;
    let m = Math.log(pc / (1 - pc)) - uArr[i];
    m = m < -8 ? -8 : m > 8 ? 8 : m;
    ownMsg[ci] = (1 - p.bpStep) * ownMsg[ci] + p.bpStep * m;
  }
  return true;
}

function bpSweeps(p, sweeps) {
  for (let s = 0; s < sweeps; s++) {
    for (let y = 0; y < p.H; y++) if (!bpLine(p, p.lines[y], p.msgC, p.msgR)) return false;
    for (let x = 0; x < p.W; x++) if (!bpLine(p, p.lines[p.H + x], p.msgR, p.msgC)) return false;
  }
  return true;
}

// Fix the most confident cells in batches, refreshing BP between batches.
// Returns false if a batch contradicts even when shrunk (caller falls to DFS).
function decimate(p, bpCap, firstSweeps, nextSweeps, batchFrac) {
  let sweeps = firstSweeps;
  while (p.unknown > 0 && work < bpCap) {
    if (!bpSweeps(p, sweeps)) return false;
    sweeps = nextSweeps;
    const cand = [];
    for (let ci = 0; ci < p.grid.length; ci++) {
      if (p.grid[ci] !== 0) continue;
      const bel = p.msgR[ci] + p.msgC[ci];
      if (Math.abs(bel) > 1.0) cand.push([Math.abs(bel), ci, bel > 0 ? 1 : -1]);
    }
    if (!cand.length) return true;
    cand.sort((a, b) => b[0] - a[0]);
    let batch = Math.min(cand.length, Math.max(16, Math.floor(p.unknown * batchFrac)));
    for (;;) {
      const checkpoint = p.trailTop;
      const seen = new Uint8Array(p.lines.length);
      const queue = [];
      for (let j = 0; j < batch; j++) {
        const ci = cand[j][1];
        setCell(p, ci, cand[j][2]);
        for (const li of [(ci / p.W) | 0, p.H + (ci % p.W)])
          if (!seen[li]) { seen[li] = 1; queue.push(li); }
      }
      if (propagate(p, queue)) break;
      undo(p, checkpoint);
      if (batch <= 8) return false;
      batch = Math.floor(batch / 2);
    }
  }
  return true;
}

function search(p, cap) {
  if (p.unknown === 0) return true;
  if (work > cap) return false;
  // Branch in the most constrained line, on its cell whose perpendicular
  // line is also most constrained.
  let bestLine = -1, bestU = 1e9;
  for (let y = 0; y < p.H; y++) if (p.rowU[y] > 0 && p.rowU[y] < bestU) { bestU = p.rowU[y]; bestLine = y; }
  for (let x = 0; x < p.W; x++) if (p.colU[x] > 0 && p.colU[x] < bestU) { bestU = p.colU[x]; bestLine = p.H + x; }
  const line = p.lines[bestLine];
  let best = -1, bestPerp = 1e9;
  for (let i = 0; i < line.n; i++) {
    const ci = line.idx[i];
    if (p.grid[ci] !== 0) continue;
    const perpU = bestLine < p.H ? p.colU[ci % p.W] : p.rowU[(ci / p.W) | 0];
    if (perpU < bestPerp) { bestPerp = perpU; best = ci; }
  }
  let first = p.density >= 0.5 ? 1 : -1;
  if (p.useBelief) {
    work += 4;
    let bestConf = -1;
    for (let ci = 0; ci < p.grid.length; ci++) {
      if (p.grid[ci] !== 0) continue;
      const bel = p.belief[ci];
      if (Math.abs(bel) > bestConf) { bestConf = Math.abs(bel); best = ci; first = bel > 0 ? 1 : -1; }
    }
  }
  for (const v of [first, -first]) {
    const checkpoint = p.trailTop;
    setCell(p, best, v);
    if (propagate(p, [(best / p.W) | 0, p.H + (best % p.W)]) && search(p, cap)) return true;
    undo(p, checkpoint);
    if (work > cap) return false;
  }
  return false;
}

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const p = makePuzzle(W, H, lines.slice(1, 1 + H).map(clue), lines.slice(1 + H, 1 + H + W).map(clue));
  return { id, p };
});
// Smallest first so easy points land before the big grids eat the budget.
puzzles.sort((a, b) => a.p.W * a.p.H - b.p.W * b.p.H);
let budgetLeft = 800000;
let weightLeft = puzzles.reduce((s, q) => s + Math.pow(q.p.W * q.p.H, 1.5), 0);
for (const { id, p } of puzzles) {
  const w = Math.pow(p.W * p.H, 1.5);
  const cap = work + Math.floor((budgetLeft * w) / weightLeft);
  const startWork = work;
  const okLine = propagate(p, p.lines.map((_, i) => i));
  let solved = false;
  if (okLine) {
    if (p.unknown <= 80) {
      solved = search(p, cap);
    } else {
      // Attempts with cumulative sub-caps: BP-guided DFS first (it can
      // backtrack wrong guesses), then a slower BP, then decimation, then
      // plain DFS. Each attempt restarts from the line-propagated grid.
      const checkpoint = p.trailTop;
      const share = cap - startWork;
      const attempts = [
        { kind: 'bp', sweeps: 28, step: 0.5, until: 0.35, abs: 70000 },
        { kind: 'bp', sweeps: 50, step: 0.35, until: 0.65, abs: 160000 },
        { kind: 'decimate', until: 0.85, abs: 280000 },
        { kind: 'plain', until: 1.0, abs: Infinity },
      ];
      for (const a of attempts) {
        undo(p, checkpoint);
        const attemptCap = startWork + Math.min(Math.floor(share * a.until), a.abs);
        if (a.kind === 'bp') {
          p.msgR.fill(0); p.msgC.fill(0);
          p.bpStep = a.step;
          p.useBelief = true;
          if (!bpSweeps(p, a.sweeps)) continue;
        } else if (a.kind === 'decimate') {
          p.useBelief = true;
          decimate(p, startWork + Math.min(Math.floor(share * 0.8), 240000), 6, 6, 0.05);
        } else {
          p.useBelief = false;
        }
        for (let ci = 0; ci < p.grid.length; ci++) p.belief[ci] = p.msgR[ci] + p.msgC[ci];
        if (p.unknown === 0 || search(p, attemptCap)) { solved = true; break; }
      }
      if (!solved) undo(p, checkpoint);
    }
  }
  budgetLeft -= work - startWork;
  weightLeft -= w;
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += p.grid[y * p.W + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
