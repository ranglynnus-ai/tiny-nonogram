// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
// One program answers every instance of a set: read <input>/<id>/puzzle.txt, write
// <output>/<id>/solution.txt with a grid that satisfies every row and column clue.
//
// Method, by puzzle size. Small puzzles: exact line solving by forward/backward
// dynamic programming (for each line, the cells every consistent block placement
// agrees on), constraint propagation, probing (each unknown cell tried both ways
// under propagation), and depth-first search — that stack settles them outright.
// Larger puzzles are too under-constrained for propagation to grip, so they go
// through belief propagation over the same line automata (weighted forward/
// backward passes give every cell a marginal under each line's placements);
// BP's rounded grid is then finished by clamping believed regions as givens
// for the exact solver, walking a ladder of clamp sets under a total work
// budget. The largest, sparsest puzzles that still resist go to simulated
// annealing over row placements (exact min-Hamming column cost, initialized
// from belief-weighted samples), an exact repair around the annealer's best
// grid, a small belief-guided search, and a greedy placement sampler. A
// puzzle may have many solutions and the first complete grid found counts.
//
// Determinism: the program reads no clock and no uncontrolled randomness. All
// effort is capped by fixed counts (BP rounds, line solves, restarts with a
// puzzle-seeded stream), never by time, so two executions of the same set
// write byte-identical answers.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Exact line solver. solveLine(line, clue, out) writes into `out` the state each
// cell has in every arrangement of `clue`'s blocks that fits `line` (UNKNOWN when
// arrangements disagree), and returns false when no arrangement fits.
// Scratch buffers are module-level and reused; calls are never nested.
// ---------------------------------------------------------------------------
let scPrefF = new Int32Array(0);
let scPrefE = new Int32Array(0);
let scFwd = new Uint8Array(0);
let scBwd = new Uint8Array(0);
let scFill = new Int32Array(0);
let scCanE = new Uint8Array(0);

function ensureScratch(L, K) {
  const need = (K + 1) * (L + 2);
  if (scFwd.length < need) {
    scFwd = new Uint8Array(need);
    scBwd = new Uint8Array(need);
  }
  if (scPrefF.length < L + 1) {
    scPrefF = new Int32Array(L + 1);
    scPrefE = new Int32Array(L + 1);
    scFill = new Int32Array(L + 1);
    scCanE = new Uint8Array(L);
  }
}

function solveLine(line, clue, out) {
  const L = line.length;
  const K = clue.length;
  ensureScratch(L, K);
  const prefF = scPrefF;
  const prefE = scPrefE;
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  // The two prefix checks are written inline everywhere below: as closures
  // they cost more than the DP itself at these line lengths.
  // fwd[j * W1 + i]: blocks 0..j-1 fit inside the prefix [0, i).
  const W1 = L + 1;
  const fwd = scFwd;
  fwd.fill(0, 0, (K + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= K; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let ok = i > 0 && fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && prefE[i] - prefE[s] === 0) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[K * W1 + L] !== 1) return false;

  // bwd[j * W2 + i]: blocks j..K-1 fit inside the suffix [i, L).
  const W2 = L + 2;
  const bwd = scBwd;
  bwd.fill(0, 0, (K + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[K * W2 + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
  for (let j = K - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && prefE[e] - prefE[i] === 0) {
        if (j === K - 1) ok = bwd[K * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // canE[c]: some consistent arrangement leaves cell c empty.
  const canE = scCanE;
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= K; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canE[c] = 1;
        break;
      }
    }
  }

  // Fill coverage: difference array over every feasible placement of every block.
  const fill = scFill;
  fill.fill(0, 0, L + 1);
  for (let j = 0; j < K; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (prefE[s + len] - prefE[s] !== 0) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === K - 1
          ? bwd[K * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fill[s]++;
      fill[e]--;
    }
  }

  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fill[c];
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// A puzzle solver instance: grid plus propagation/probing/search state.
// `work` counts line solves spent on this puzzle; every budget below is in
// those units, which keeps the whole run deterministic.
// ---------------------------------------------------------------------------
function makeSolver(W, H, rowClues, colClues) {
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const stack = [];
  let work = 0;

  // Whether a complete line's cells reproduce its clue exactly.
  function lineMatches(buf, clue) {
    let ci = 0;
    let run = 0;
    for (let i = 0; i < buf.length; i++) {
      if (buf[i] === FILLED) run++;
      else if (run > 0) {
        if (clue[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
    if (run > 0) {
      if (clue[ci] !== run) return false;
      ci++;
    }
    return ci === clue.length;
  }

  // Propagate `grid` from the dirty lines on the stack; false on contradiction.
  // A line that is already complete is verified instead of solved: a line can be
  // completed by cross-direction deductions that break its own clue, and only
  // this check notices.
  function propagate(grid) {
    while (stack.length > 0) {
      const code = stack.pop();
      if (code < H) {
        const y = code;
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        const base = y * W;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[base + x];
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!lineMatches(rowBuf, rowClues[y])) return false;
          continue;
        }
        work++;
        if (!solveLine(rowBuf, rowClues[y], rowOut)) return false;
        for (let x = 0; x < W; x++) {
          const v = rowOut[x];
          if (v !== UNKNOWN && v !== rowBuf[x]) {
            grid[base + x] = v;
            if (!colDirty[x]) {
              colDirty[x] = 1;
              stack.push(H + x);
            }
          }
        }
      } else {
        const x = code - H;
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x];
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!lineMatches(colBuf, colClues[x])) return false;
          continue;
        }
        work++;
        if (!solveLine(colBuf, colClues[x], colOut)) return false;
        for (let y = 0; y < H; y++) {
          const v = colOut[y];
          if (v !== UNKNOWN && v !== colBuf[y]) {
            grid[y * W + x] = v;
            if (!rowDirty[y]) {
              rowDirty[y] = 1;
              stack.push(y);
            }
          }
        }
      }
    }
    return true;
  }

  function seedAll() {
    stack.length = 0;
    for (let y = 0; y < H; y++) {
      rowDirty[y] = 1;
      stack.push(y);
    }
    for (let x = 0; x < W; x++) {
      colDirty[x] = 1;
      stack.push(H + x);
    }
  }

  function seedCell(y, x) {
    stack.length = 0;
    rowDirty.fill(0);
    colDirty.fill(0);
    rowDirty[y] = 1;
    stack.push(y);
    colDirty[x] = 1;
    stack.push(H + x);
  }

  function seedChanged(cells) {
    stack.length = 0;
    rowDirty.fill(0);
    colDirty.fill(0);
    for (const cell of cells) {
      const y = (cell / W) | 0;
      const x = cell % W;
      if (!rowDirty[y]) {
        rowDirty[y] = 1;
        stack.push(y);
      }
      if (!colDirty[x]) {
        colDirty[x] = 1;
        stack.push(H + x);
      }
    }
  }

  function isComplete(grid) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  // One probing trial: copy the grid, set the cell, propagate incrementally.
  function trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    seedCell((cell / W) | 0, cell % W);
    const ok = propagate(g);
    return { g, ok };
  }

  // Probing on `grid` (mutated in place): try every unknown cell both ways; a
  // value that contradicts is ruled out, and the cells both trials settle the
  // same way are kept. Repeats until a full pass moves nothing or the probing
  // budget (in line solves) runs out. Returns 'solved' | 'stuck' | 'contradiction'.
  function probe(grid, budget) {
    const startWork = work;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (work - startWork > budget) return 'stuck';
        const a = trial(grid, cell, FILLED);
        if (a.ok && isComplete(a.g)) {
          grid.set(a.g);
          return 'solved';
        }
        const b = trial(grid, cell, EMPTY);
        if (!a.ok && !b.ok) return 'contradiction';
        if (!a.ok) {
          grid.set(b.g);
          moved = true;
          continue;
        }
        if (!b.ok) {
          grid.set(a.g);
          moved = true;
          continue;
        }
        if (isComplete(b.g)) {
          grid.set(b.g);
          return 'solved';
        }
        // Merge the deductions both trials agree on, then propagate them.
        const changed = [];
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
            grid[i] = a.g[i];
            changed.push(i);
          }
        }
        if (changed.length > 0) {
          seedChanged(changed);
          if (!propagate(grid)) return 'contradiction';
          if (isComplete(grid)) return 'solved';
          moved = true;
        }
      }
    }
    return 'stuck';
  }

  // Choose the branch cell: an unknown cell of the line (row or column) holding
  // the fewest unknown cells, preferring the cell whose crossing line is tight.
  function branchCell(grid) {
    let bestLineUnknowns = Infinity;
    let bestCell = -1;
    let bestCross = Infinity;
    const rowUnknowns = new Int32Array(H);
    const colUnknowns = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let x = 0; x < W; x++) {
        if (grid[base + x] === UNKNOWN) {
          rowUnknowns[y]++;
          colUnknowns[x]++;
        }
      }
    }
    for (let y = 0; y < H; y++) {
      const n = rowUnknowns[y];
      if (n === 0 || n > bestLineUnknowns) continue;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        if (grid[base + x] !== UNKNOWN) continue;
        if (n < bestLineUnknowns || colUnknowns[x] < bestCross) {
          bestLineUnknowns = n;
          bestCross = colUnknowns[x];
          bestCell = base + x;
        }
        break;
      }
    }
    for (let x = 0; x < W; x++) {
      const n = colUnknowns[x];
      if (n === 0 || n > bestLineUnknowns) continue;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        if (n < bestLineUnknowns || rowUnknowns[y] < bestCross) {
          bestLineUnknowns = n;
          bestCross = rowUnknowns[y];
          bestCell = y * W + x;
        }
        break;
      }
    }
    return bestCell;
  }

  // Which value to try first at a branch cell: the one the row's remaining clue
  // mass favours (filled when at least half the unknown cells must be filled).
  function firstValue(grid, cell) {
    const y = (cell / W) | 0;
    const base = y * W;
    let need = 0;
    for (const len of rowClues[y]) need += len;
    let filled = 0;
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      if (grid[base + x] === FILLED) filled++;
      else if (grid[base + x] === UNKNOWN) unknown++;
    }
    return need - filled >= unknown - (need - filled) ? FILLED : EMPTY;
  }

  // Belt-and-braces check of a complete grid against every clue.
  function verifyGrid(grid) {
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[base + x];
      if (!lineMatches(rowBuf, rowClues[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (!lineMatches(colBuf, colClues[x])) return false;
    }
    return true;
  }

  // Depth-first search with an explicit stack. `lineCap` bounds the puzzle's
  // total line solves; probeBudget bounds one probing call. Both deterministic.
  // `givens`, when given, is a starting grid whose settled cells are fixed.
  // `guide`, when given, is a per-cell belief: the search branches on the
  // most confident unknown cell first and tries its believed value first,
  // which lets it follow a belief-propagation result without hard-clamping
  // any of it (a wrong belief is just a branch the search can back out of).
  function solve(lineCap, rootProbeBudget, nodeProbeBudget, givens, guide) {
    const root = givens ? givens.slice() : new Int8Array(W * H);
    seedAll();
    if (!propagate(root)) return null;
    let status = isComplete(root) ? 'solved' : probe(root, Math.min(rootProbeBudget, lineCap - work));
    if (status === 'contradiction') return null;
    if (status === 'solved') return verifyGrid(root) ? root : null;
    let order = null;
    if (guide) {
      order = Array.from({ length: W * H }, (_, i) => i);
      order.sort((a, b) => Math.abs(guide[b] - 0.5) - Math.abs(guide[a] - 0.5) || a - b);
    }
    const pickCell = (grid) => {
      if (!order) return branchCell(grid);
      for (const idx of order) if (grid[idx] === UNKNOWN) return idx;
      return -1;
    };
    const pickFirst = (grid, cell) =>
      order ? (guide[cell] >= 0.5 ? FILLED : EMPTY) : firstValue(grid, cell);
    let cell = pickCell(root);
    if (cell === -1) return verifyGrid(root) ? root : null;
    const frames = [{ grid: root, cell, first: pickFirst(root, cell), stage: 0 }];
    while (frames.length > 0) {
      const fr = frames[frames.length - 1];
      if (fr.stage >= 2) {
        frames.pop();
        continue;
      }
      const value = fr.stage === 0 ? fr.first : fr.first === FILLED ? EMPTY : FILLED;
      fr.stage++;
      if (work > lineCap) return null;
      const g = fr.grid.slice();
      const cy = (fr.cell / W) | 0;
      const cx = fr.cell % W;
      g[fr.cell] = value;
      seedCell(cy, cx);
      if (!propagate(g)) continue;
      status = isComplete(g) ? 'solved' : probe(g, Math.min(nodeProbeBudget, lineCap - work));
      if (status === 'contradiction') continue;
      if (status === 'solved') {
        if (verifyGrid(g)) return g;
        continue;
      }
      const next = pickCell(g);
      if (next === -1) {
        if (verifyGrid(g)) return g;
        continue;
      }
      frames.push({ grid: g, cell: next, first: pickFirst(g, next), stage: 0 });
    }
    return null;
  }

  return { solve, workUsed: () => work };
}

// ---------------------------------------------------------------------------
// Belief propagation for the large, sparse tier. Each cell carries two
// messages (from its row clue and from its column clue); a line's outgoing
// messages come from a forward/backward pass over the line's block automaton
// weighted by the incoming messages, which yields every cell's marginal under
// the line's placements. Iterating the two directions drives nearly every
// cell's belief to near 0 or 1 on these puzzles; the rounded grid then has
// only a few broken lines left, and the exact solver finishes the job with
// the consistent region clamped as givens. All rounds and damping are fixed
// counts, so the result is deterministic.
// ---------------------------------------------------------------------------
function makeLineAutomaton(clue, L) {
  const K = clue.length;
  const stride = L + 2;
  const idOf = new Int32Array((K + 1) * stride).fill(-1);
  const js = [];
  const rs = [];
  const getId = (j, r) => {
    const key = j * stride + r;
    let id = idOf[key];
    if (id === -1) {
      id = js.length;
      idOf[key] = id;
      js.push(j);
      rs.push(r);
    }
    return id;
  };
  const start = getId(0, 0);
  const trans = [];
  const queue = [start];
  const seen = new Uint8Array((K + 1) * stride);
  seen[0] = 1;
  while (queue.length > 0) {
    const s = queue.pop();
    const j = js[s];
    const r = rs[s];
    let e = -1;
    let f = -1;
    if (r === 0) {
      e = getId(j, 0);
      if (j < K) f = getId(j, 1);
    } else {
      if (r < clue[j]) f = getId(j, r + 1);
      if (r === clue[j]) e = getId(j + 1, 0);
    }
    trans[s] = [e, f];
    for (const ns of [e, f]) {
      if (ns >= 0 && !seen[js[ns] * stride + rs[ns]]) {
        seen[js[ns] * stride + rs[ns]] = 1;
        queue.push(ns);
      }
    }
  }
  const S = js.length;
  const accepting = new Uint8Array(S);
  for (let s = 0; s < S; s++) {
    const j = js[s];
    const r = rs[s];
    accepting[s] = (j === K && r === 0) || (r > 0 && j === K - 1 && r === clue[j]) ? 1 : 0;
  }
  return {
    L,
    S,
    start,
    trans,
    accepting,
    fwd: new Float64Array((L + 1) * S),
    bwd: new Float64Array((L + 1) * S),
  };
}

// Per-cell filled marginals of one line under per-cell weights wE/wF.
// Forward and backward passes are normalized per position, which leaves the
// marginals exact (the scale cancels in each cell's ratio).
function lineMarginals(line, wE, wF, outP) {
  const { L, S, start, trans, accepting, fwd, bwd } = line;
  fwd.fill(0);
  bwd.fill(0);
  fwd[start] = 1;
  for (let i = 0; i < L; i++) {
    const cur = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const v = fwd[cur + s];
      if (v === 0) continue;
      const [e, f] = trans[s];
      if (e >= 0) fwd[nxt + e] += v * wE[i];
      if (f >= 0) fwd[nxt + f] += v * wF[i];
    }
    let sum = 0;
    for (let s = 0; s < S; s++) sum += fwd[nxt + s];
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) fwd[nxt + s] *= inv;
  }
  for (let s = 0; s < S; s++) bwd[L * S + s] = accepting[s];
  for (let i = L - 1; i >= 0; i--) {
    const cur = i * S;
    const nxt = (i + 1) * S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const [e, f] = trans[s];
      let v = 0;
      if (e >= 0) v += wE[i] * bwd[nxt + e];
      if (f >= 0) v += wF[i] * bwd[nxt + f];
      bwd[cur + s] = v;
      sum += v;
    }
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) bwd[cur + s] *= inv;
  }
  for (let i = 0; i < L; i++) {
    const cur = i * S;
    const nxt = (i + 1) * S;
    let pf = 0;
    let pe = 0;
    for (let s = 0; s < S; s++) {
      const fv = fwd[cur + s];
      if (fv === 0) continue;
      const [e, f] = trans[s];
      if (f >= 0) pf += fv * wF[i] * bwd[nxt + f];
      if (e >= 0) pe += fv * wE[i] * bwd[nxt + e];
    }
    outP[i] = pf + pe === 0 ? 0.5 : pf / (pf + pe);
  }
  return true;
}

// Run belief propagation; returns the best snapshot seen (BP can oscillate):
// { belief, rounded, badRows, badCols, bad }. Checks the rounded grid every 5
// rounds and stops early when it is a solution or when beliefs have converged
// enough for the finisher (nearly all cells confident, few broken lines).
// `frozen` optionally pins cells (0 = free, 1 = filled, 2 = empty): a frozen
// cell's value feeds every line computation and its messages never move.
// `warm` optionally supplies starting messages { msgR, msgC }.
function bpRun(W, H, rowClues, colClues, rounds, damp, frozen, warm) {
  const rowLines = rowClues.map((c) => makeLineAutomaton(c, W));
  const colLines = colClues.map((c) => makeLineAutomaton(c, H));
  const msgR = warm ? warm.msgR.slice() : new Float64Array(W * H).fill(0.5);
  const msgC = warm ? warm.msgC.slice() : new Float64Array(W * H).fill(0.5);
  if (frozen) {
    for (let i = 0; i < W * H; i++) {
      if (frozen[i] === 1) {
        msgR[i] = 1 - 1e-6;
        msgC[i] = 1 - 1e-6;
      } else if (frozen[i] === 2) {
        msgR[i] = 1e-6;
        msgC[i] = 1e-6;
      }
    }
  }
  const maxL = Math.max(W, H);
  const wE = new Float64Array(maxL);
  const wF = new Float64Array(maxL);
  const marg = new Float64Array(maxL);
  const belief = new Float64Array(W * H);
  const FLOOR = 1e-6;

  function updateMessages(lines, horizontal, incoming, outgoing) {
    const outer = horizontal ? H : W;
    const inner = horizontal ? W : H;
    for (let o = 0; o < outer; o++) {
      for (let i = 0; i < inner; i++) {
        const cell = horizontal ? o * W + i : i * W + o;
        if (frozen && frozen[cell] !== 0) {
          wF[i] = frozen[cell] === 1 ? 1 : 0;
          wE[i] = frozen[cell] === 1 ? 0 : 1;
        } else {
          const p = incoming[cell];
          wF[i] = p;
          wE[i] = 1 - p;
        }
      }
      if (!lineMarginals(lines[o], wE, wF, marg)) continue;
      for (let i = 0; i < inner; i++) {
        const cell = horizontal ? o * W + i : i * W + o;
        if (frozen && frozen[cell] !== 0) continue;
        const a = incoming[cell];
        const mOdds = marg[i] / (1 - marg[i] + 1e-12) / (a / (1 - a + 1e-12));
        let pNew = mOdds / (1 + mOdds);
        pNew = Math.min(1 - FLOOR, Math.max(FLOOR, pNew));
        const old = outgoing[cell];
        const lo = Math.log(pNew / (1 - pNew)) * damp + Math.log(old / (1 - old)) * (1 - damp);
        outgoing[cell] = 1 / (1 + Math.exp(-lo));
      }
    }
  }

  function roundedAndBad() {
    const rounded = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const o = (msgR[i] / (1 - msgR[i])) * (msgC[i] / (1 - msgC[i]));
      belief[i] = o / (1 + o);
      rounded[i] = belief[i] >= 0.5 ? 1 : 0;
    }
    const badRows = new Uint8Array(H);
    const badCols = new Uint8Array(W);
    for (let y = 0; y < H; y++) {
      let ci = 0;
      let run = 0;
      let ok = true;
      const clue = rowClues[y];
      for (let x = 0; x < W; x++) {
        if (rounded[y * W + x]) run++;
        else if (run > 0) {
          if (clue[ci] !== run) { ok = false; break; }
          ci++;
          run = 0;
        }
      }
      if (ok && run > 0) {
        if (clue[ci] !== run) ok = false;
        else ci++;
      }
      if (ok && ci !== clue.length) ok = false;
      badRows[y] = ok ? 0 : 1;
    }
    for (let x = 0; x < W; x++) {
      let ci = 0;
      let run = 0;
      let ok = true;
      const clue = colClues[x];
      for (let y = 0; y < H; y++) {
        if (rounded[y * W + x]) run++;
        else if (run > 0) {
          if (clue[ci] !== run) { ok = false; break; }
          ci++;
          run = 0;
        }
      }
      if (ok && run > 0) {
        if (clue[ci] !== run) ok = false;
        else ci++;
      }
      if (ok && ci !== clue.length) ok = false;
      badCols[x] = ok ? 0 : 1;
    }
    return { rounded, badRows, badCols };
  }

  let result = null;
  let bestBad = Infinity;
  for (let round = 1; round <= rounds; round++) {
    updateMessages(rowLines, true, msgC, msgR);
    updateMessages(colLines, false, msgR, msgC);
    if (round % 5 === 0 || round === rounds) {
      const cur = roundedAndBad();
      let bad = 0;
      for (const v of cur.badRows) bad += v;
      for (const v of cur.badCols) bad += v;
      if (bad < bestBad) {
        // Snapshot the best state seen; BP can oscillate after a good round.
        bestBad = bad;
        result = {
          rounded: cur.rounded,
          badRows: cur.badRows,
          badCols: cur.badCols,
          beliefSnap: belief.slice(),
          msgR: msgR.slice(),
          msgC: msgC.slice(),
          bad,
        };
      }
      if (bad === 0) break;
      // Early stop: converged enough for the finisher to take over.
      let conf = 0;
      for (let i = 0; i < W * H; i++) {
        if (belief[i] > 0.99 || belief[i] < 0.01) conf++;
      }
      if (bad <= 30 && conf >= 0.97 * W * H) break;
    }
  }
  return {
    belief: result.beliefSnap,
    rounded: result.rounded,
    badRows: result.badRows,
    badCols: result.badCols,
    bad: result.bad,
    msgR: result.msgR,
    msgC: result.msgC,
  };
}

// ---------------------------------------------------------------------------
// Large-puzzle strategy: randomized greedy row placement with restarts.
// Each column is an automaton over its clue with an exact feasibility table
// (can this column still be completed in the rows that remain?). Rows are
// placed top to bottom; a row's placement is sampled from all placements the
// column automata allow, weighted by the placement-count DP, so attempts
// differ. When a row has no allowed placement the attempt is abandoned and
// restarted. The random stream is a fixed-seed xoshiro128** seeded from the
// puzzle itself, and the attempt count is fixed, so results are deterministic.
// ---------------------------------------------------------------------------
function buildColumn(clue, H) {
  const K = clue.length;
  const stride = H + 2;
  const idOf = new Int32Array((K + 1) * stride).fill(-1);
  const js = [];
  const rs = [];
  const getId = (j, r) => {
    const key = j * stride + r;
    let id = idOf[key];
    if (id === -1) {
      id = js.length;
      idOf[key] = id;
      js.push(j);
      rs.push(r);
    }
    return id;
  };
  const start = getId(0, 0);
  const trans = [];
  const queue = [start];
  const seen = new Uint8Array((K + 1) * stride);
  seen[0] = 1;
  while (queue.length > 0) {
    const s = queue.pop();
    const j = js[s];
    const r = rs[s];
    let onEmpty = -1;
    let onFilled = -1;
    if (r === 0) {
      onEmpty = getId(j, 0);
      if (j < K) onFilled = getId(j, 1);
    } else {
      if (r < clue[j]) onFilled = getId(j, r + 1);
      if (r === clue[j]) onEmpty = getId(j + 1, 0);
    }
    trans[s] = [onEmpty, onFilled];
    for (const ns of [onEmpty, onFilled]) {
      if (ns >= 0 && !seen[js[ns] * stride + rs[ns]]) {
        seen[js[ns] * stride + rs[ns]] = 1;
        queue.push(ns);
      }
    }
  }
  const S = js.length;
  const feas = new Uint8Array(S * (H + 1));
  for (let s = 0; s < S; s++) {
    const j = js[s];
    const r = rs[s];
    feas[s * (H + 1)] = (j === K && r === 0) || (r > 0 && j === K - 1 && r === clue[j]) ? 1 : 0;
  }
  for (let t = 1; t <= H; t++) {
    for (let s = 0; s < S; s++) {
      const [e, f] = trans[s];
      feas[s * (H + 1) + t] =
        (e >= 0 && feas[e * (H + 1) + t - 1]) || (f >= 0 && feas[f * (H + 1) + t - 1]) ? 1 : 0;
    }
  }
  return { start, trans, feas, H };
}

// xoshiro128** over a seed derived from the puzzle, so the stream is a pure
// function of the puzzle and identical on every engine.
function makeRand(W, H, rowClues, colClues) {
  let h = 2166136261 >>> 0;
  const mix = (n) => {
    h ^= n >>> 0;
    h = Math.imul(h, 16777619);
  };
  mix(W);
  mix(H);
  for (const clue of rowClues) {
    mix(clue.length);
    for (const len of clue) mix(len);
  }
  for (const clue of colClues) {
    mix(clue.length);
    for (const len of clue) mix(len);
  }
  const st = new Int32Array(4);
  for (let i = 0; i < 4; i++) {
    mix(h + i);
    st[i] = h | 0;
  }
  if ((st[0] | st[1] | st[2] | st[3]) === 0) st[0] = 1;
  const rotl = (x, k) => (x << k) | (x >>> (32 - k));
  function u32() {
    const result = Math.imul(rotl(Math.imul(st[1], 5), 7), 9) >>> 0;
    const t = st[1] << 9;
    st[2] ^= st[0];
    st[3] ^= st[1];
    st[1] ^= st[2];
    st[0] ^= st[3];
    st[2] ^= t;
    st[3] = rotl(st[3], 11);
    return result;
  }
  return { float: () => u32() / 4294967296 };
}

// Count (capped) the placements of `clue` consistent with per-cell masks
// (bit 1 = empty allowed, bit 2 = filled allowed), then sample one placement
// with probability proportional to the counts. Returns null when none exists.
const COUNT_CAP = 1e15;
function samplePlacement(clue, masks, L, rand) {
  const K = clue.length;
  const line = new Int8Array(L);
  for (let c = 0; c < L; c++) {
    const m = masks[c];
    if (m === 2) line[c] = 1;
    else if (m === 1) line[c] = 2;
    else if (m === 0) return null;
  }
  const prefE = new Int32Array(L + 1);
  const prefF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === 1 ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === 2 ? 1 : 0);
  }
  const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
  const noFilled = (a, b) => prefF[b] - prefF[a] === 0;
  // cnt[j * W1 + i]: ways to place blocks j..K-1 inside [i, L) from a boundary.
  const W1 = L + 1;
  const cnt = new Float64Array((K + 1) * W1);
  for (let i = 0; i <= L; i++) cnt[K * W1 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = K - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W1;
    const next = (j + 1) * W1;
    cnt[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let total = 0;
      if (line[i] !== 1) total += cnt[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (e === L) {
          if (j === K - 1) total += 1;
        } else if (line[e] !== 1) {
          total += cnt[next + e + 1];
        }
      }
      cnt[base + i] = total > COUNT_CAP ? COUNT_CAP : total;
    }
  }
  if (cnt[0] === 0) return null;
  // Weighted walk from boundary (0, 0).
  const acc = new Uint8Array(L);
  let j = 0;
  let i = 0;
  while (i < L) {
    const len = j < K ? clue[j] : 0;
    const e = i + len;
    let wEmpty = 0;
    let wBlock = 0;
    if (line[i] !== 1) wEmpty = cnt[j * W1 + i + 1];
    if (j < K && e <= L && noEmpty(i, e)) {
      if (e === L) wBlock = j === K - 1 ? 1 : 0;
      else if (line[e] !== 1) wBlock = cnt[(j + 1) * W1 + e + 1];
    }
    const total = wEmpty + wBlock;
    if (total === 0) return null; // cannot happen when cnt[0] > 0
    if (rand.float() * total < wBlock) {
      for (let c = i; c < e; c++) acc[c] = 1;
      if (e < L) acc[e] = 0;
      j++;
      i = e === L ? L : e + 1;
    } else {
      acc[i] = 0;
      i++;
    }
  }
  return acc;
}

function greedySolve(W, H, rowClues, colClues, maxAttempts) {
  const cols = colClues.map((c) => buildColumn(c, H));
  const rand = makeRand(W, H, rowClues, colClues);
  const startStates = new Int32Array(W);
  for (let x = 0; x < W; x++) startStates[x] = cols[x].start;

  function masksFor(y, states) {
    const t = H - y - 1;
    const masks = new Uint8Array(W);
    for (let x = 0; x < W; x++) {
      const col = cols[x];
      const [e, f] = col.trans[states[x]];
      let m = 0;
      if (e >= 0 && col.feas[e * (H + 1) + t]) m |= 1;
      if (f >= 0 && col.feas[f * (H + 1) + t]) m |= 2;
      masks[x] = m;
    }
    return masks;
  }

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    let states = startStates;
    const placed = [];
    let ok = true;
    for (let y = 0; y < H; y++) {
      const p = samplePlacement(rowClues[y], masksFor(y, states), W, rand);
      if (p === null) {
        ok = false;
        break;
      }
      placed.push(p);
      const newStates = new Int32Array(W);
      for (let x = 0; x < W; x++) newStates[x] = cols[x].trans[states[x]][p[x]];
      states = newStates;
    }
    if (ok) {
      const grid = new Int8Array(W * H);
      for (let y = 0; y < H; y++) {
        const base = y * W;
        for (let x = 0; x < W; x++) grid[base + x] = placed[y][x] === 1 ? FILLED : EMPTY;
      }
      return grid;
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// Simulated annealing over row placements, scored by the exact min-Hamming
// distance of every column to its clue (automaton DP). Initialized from
// belief-weighted row samples, so it starts near BP's basin; used as the
// hard-case engine for the largest, sparsest puzzles where both exact
// search and clamp-and-solve fail. Fully deterministic: the RNG is seeded
// from the puzzle content and the budget is a fixed step count.
// ---------------------------------------------------------------------------

function colAutomaton(clue, H) {
  const K = clue.length;
  const stride = H + 2;
  const idOf = new Int32Array((K + 1) * stride).fill(-1);
  const js = [];
  const rs = [];
  const getId = (j, r) => {
    const k = j * stride + r;
    let id = idOf[k];
    if (id === -1) {
      id = js.length;
      idOf[k] = id;
      js.push(j);
      rs.push(r);
    }
    return id;
  };
  const start = getId(0, 0);
  const trans = [];
  const queue = [start];
  const seen = new Set([start]);
  while (queue.length) {
    const s = queue.pop();
    const j = js[s];
    const r = rs[s];
    let e = -1;
    let f = -1;
    if (r === 0) {
      e = getId(j, 0);
      if (j < K) f = getId(j, 1);
    } else {
      if (r < clue[j]) f = getId(j, r + 1);
      if (r === clue[j]) e = getId(j + 1, 0);
    }
    trans[s] = [e, f];
    for (const ns of [e, f]) if (ns >= 0 && !seen.has(ns)) { seen.add(ns); queue.push(ns); }
  }
  const S = js.length;
  const accepting = new Uint8Array(S);
  for (let s = 0; s < S; s++) {
    const j = js[s];
    const r = rs[s];
    accepting[s] = (j === K && r === 0) || (r > 0 && j === K - 1 && r === clue[j]) ? 1 : 0;
  }
  return { S, start, trans, accepting };
}

// Sample a placement of `clue` in a line of length L with per-cell weights
// (wF for filled, wE for empty), in log space.
function weightedSampleLine(clue, wE, wF, L, rand) {
  const K = clue.length;
  const lwE = new Float64Array(L);
  const lwF = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    lwE[i] = Math.log(Math.max(wE[i], 1e-12));
    lwF[i] = Math.log(Math.max(wF[i], 1e-12));
  }
  const prefF = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) prefF[i + 1] = prefF[i] + lwF[i];
  const W1 = L + 1;
  const lw = new Float64Array((K + 1) * W1).fill(-Infinity);
  const sumRange = (arr, x, y) => {
    let s = 0;
    for (let i = x; i < y; i++) s += arr[i];
    return s;
  };
  for (let i = 0; i <= L; i++) lw[K * W1 + i] = sumRange(lwE, i, L);
  const lse = (x, y) =>
    x === -Infinity ? y : y === -Infinity ? x : x > y ? x + Math.log1p(Math.exp(y - x)) : y + Math.log1p(Math.exp(x - y));
  for (let j = K - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W1;
    const next = (j + 1) * W1;
    lw[base + L] = -Infinity;
    for (let i = L - 1; i >= 0; i--) {
      let v = lwE[i] + lw[base + i + 1];
      const e = i + len;
      if (e <= L) {
        const tail = e === L ? (j === K - 1 ? 0 : -Infinity) : lwE[e] + lw[next + e + 1];
        if (tail !== -Infinity) v = lse(v, prefF[e] - prefF[i] + tail);
      }
      lw[base + i] = v;
    }
  }
  if (lw[0] === -Infinity) return null;
  const acc = new Uint8Array(L);
  let j = 0;
  let i = 0;
  while (i < L) {
    const len = j < K ? clue[j] : 0;
    const e = i + len;
    const lwEmpty = lwE[i] + lw[j * W1 + i + 1];
    let lwBlock = -Infinity;
    if (j < K && e <= L) {
      const tail = e === L ? (j === K - 1 ? 0 : -Infinity) : lwE[e] + lw[(j + 1) * W1 + e + 1];
      if (tail !== -Infinity) lwBlock = prefF[e] - prefF[i] + tail;
    }
    const pickBlock =
      lwBlock !== -Infinity &&
      (lwEmpty === -Infinity || rand.float() < 1 / (1 + Math.exp(lwEmpty - lwBlock)));
    if (pickBlock) {
      for (let c = i; c < e; c++) acc[c] = 1;
      j++;
      i = e === L ? L : e + 1;
    } else i++;
  }
  return acc;
}

function placementStarts(placement, W) {
  const st = [];
  let x = 0;
  while (x < W) {
    if (placement[x]) {
      const s = x;
      while (x < W && placement[x]) x++;
      st.push(s);
    } else x++;
  }
  return Int32Array.from(st);
}

// Anneal from belief-weighted samples. Returns { cost, grid } with the best
// 0/1 grid seen (cost 0 means every column matches its clue; rows always
// satisfy their clues by construction).
function saFinish(W, H, rowClues, colClues, belief, stepBudget) {
  const rand = makeRand(W, H, rowClues, colClues);
  const autos = colClues.map((c) => colAutomaton(c, H));
  let maxS = 0;
  for (const a of autos) if (a.S > maxS) maxS = a.S;
  const dpA = new Float64Array(maxS);
  const dpB = new Float64Array(maxS);
  const grid = new Uint8Array(W * H);
  const starts = [];
  const wE = new Float64Array(W);
  const wF = new Float64Array(W);
  const sampleRow = (y) => {
    for (let x = 0; x < W; x++) {
      const p = belief[y * W + x];
      wF[x] = p;
      wE[x] = 1 - p;
    }
    return weightedSampleLine(rowClues[y], wE, wF, W, rand);
  };
  for (let y = 0; y < H; y++) {
    const p = sampleRow(y);
    starts.push(placementStarts(p, W));
    for (let x = 0; x < W; x++) grid[y * W + x] = p[x];
  }
  function colCost(x) {
    const auto = autos[x];
    const S = auto.S;
    const trans = auto.trans;
    let cur = dpA;
    let nxt = dpB;
    cur.fill(Infinity, 0, S);
    cur[auto.start] = 0;
    for (let y = 0; y < H; y++) {
      nxt.fill(Infinity, 0, S);
      const cell = grid[y * W + x];
      for (let s = 0; s < S; s++) {
        const v = cur[s];
        if (v === Infinity) continue;
        const t = trans[s];
        if (t[0] >= 0) {
          const nv = v + (cell === 0 ? 0 : 1);
          if (nv < nxt[t[0]]) nxt[t[0]] = nv;
        }
        if (t[1] >= 0) {
          const nv = v + (cell === 1 ? 0 : 1);
          if (nv < nxt[t[1]]) nxt[t[1]] = nv;
        }
      }
      const tmp = cur;
      cur = nxt;
      nxt = tmp;
    }
    let best = Infinity;
    for (let s = 0; s < S; s++) if (auto.accepting[s] && cur[s] < best) best = cur[s];
    return best;
  }
  const colCosts = new Float64Array(W);
  let total = 0;
  for (let x = 0; x < W; x++) {
    colCosts[x] = colCost(x);
    total += colCosts[x];
  }
  let best = total;
  let bestGrid = grid.slice();
  let bestStarts = starts.map((s) => Int32Array.from(s));
  let lastImprove = 0;
  const badCols = [];
  const T0 = 1.2;
  const T1 = 0.02;
  const RESTART_AFTER = 30000;
  for (let step = 0; step < stepBudget; step++) {
    if (total === 0) break;
    const T = T0 * Math.pow(T1 / T0, step / stepBudget);
    if (step - lastImprove > RESTART_AFTER) {
      grid.set(bestGrid);
      for (let y = 0; y < H; y++) starts[y] = Int32Array.from(bestStarts[y]);
      for (let k = 0; k < 2; k++) {
        const y = (rand.float() * H) | 0;
        const p = sampleRow(y);
        starts[y] = placementStarts(p, W);
        for (let x = 0; x < W; x++) grid[y * W + x] = p[x];
      }
      total = 0;
      for (let x = 0; x < W; x++) {
        colCosts[x] = colCost(x);
        total += colCosts[x];
      }
      lastImprove = step;
      continue;
    }
    badCols.length = 0;
    for (let x = 0; x < W; x++) if (colCosts[x] > 0) badCols.push(x);
    const bx = badCols[(rand.float() * badCols.length) | 0];
    const y = (rand.float() * H) | 0;
    const clue = rowClues[y];
    const st = starts[y];
    const K = clue.length;
    if (K === 0) continue;
    if (rand.float() < 0.05) {
      const p = sampleRow(y);
      const changed = [];
      for (let x = 0; x < W; x++) if (grid[y * W + x] !== p[x]) changed.push(x);
      if (!changed.length) continue;
      const old = changed.map((x) => colCosts[x]);
      for (const x of changed) grid[y * W + x] = p[x];
      let delta = 0;
      const nw = changed.map((x) => {
        const c = colCost(x);
        delta += c - colCosts[x];
        return c;
      });
      if (delta <= 0 || rand.float() < Math.exp(-delta / T)) {
        changed.forEach((x, i) => {
          colCosts[x] = nw[i];
        });
        total += delta;
        starts[y] = placementStarts(p, W);
        if (total < best) {
          best = total;
          bestGrid = grid.slice();
          bestStarts = starts.map((s) => Int32Array.from(s));
          lastImprove = step;
        }
      } else {
        for (let x = 0; x < W; x++) grid[y * W + x] = 0;
        for (let j = 0; j < K; j++) for (let c = 0; c < clue[j]; c++) grid[y * W + st[j] + c] = 1;
        changed.forEach((x, i) => {
          colCosts[x] = old[i];
        });
      }
      continue;
    }
    let j = 0;
    let bd = Infinity;
    for (let jj = 0; jj < K; jj++) {
      const d = Math.abs(st[jj] - bx);
      if (d < bd) {
        bd = d;
        j = jj;
      }
    }
    if (rand.float() < 0.3) j = (rand.float() * K) | 0;
    const dir = rand.float() < 0.5 ? -1 : 1;
    const s = st[j];
    const len = clue[j];
    let x1;
    let x2;
    if (dir < 0) {
      const prevEnd = j > 0 ? st[j - 1] + clue[j - 1] : 0;
      if (s - 1 < prevEnd) continue;
      x1 = s - 1;
      x2 = s + len - 1;
    } else {
      const nextStart = j < K - 1 ? st[j + 1] : W;
      if (s + len >= nextStart) continue;
      x1 = s + len;
      x2 = s;
    }
    grid[y * W + x1] = 1;
    grid[y * W + x2] = 0;
    const c1 = colCost(x1);
    const c2 = colCost(x2);
    const delta = c1 - colCosts[x1] + (c2 - colCosts[x2]);
    if (delta <= 0 || rand.float() < Math.exp(-delta / T)) {
      colCosts[x1] = c1;
      colCosts[x2] = c2;
      total += delta;
      st[j] = s + dir;
      if (total < best) {
        best = total;
        bestGrid = grid.slice();
        bestStarts = starts.map((s2) => Int32Array.from(s2));
        lastImprove = step;
      }
    } else {
      grid[y * W + x1] = 0;
      grid[y * W + x2] = 1;
    }
  }
  return { cost: best, grid: bestGrid };
}

// Exact repair around a near-valid 0/1 grid: cells outside the bad lines
// (optionally widened by one ring) become givens, the rest is searched.
function repairFromGrid(solver, W, H, rows, cols, grid01) {
  const badR = new Uint8Array(H);
  const badC = new Uint8Array(W);
  const matches = (cells, clue) => {
    let ci = 0;
    let run = 0;
    for (const c of cells) {
      if (c) run++;
      else if (run) {
        if (clue[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
    if (run) {
      if (clue[ci] !== run) return false;
      ci++;
    }
    return ci === clue.length;
  };
  const rowCells = new Array(W);
  const colCells = new Array(H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowCells[x] = grid01[y * W + x];
    if (!matches(rowCells, rows[y])) badR[y] = 1;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colCells[y] = grid01[y * W + x];
    if (!matches(colCells, cols[x])) badC[x] = 1;
  }
  for (const expand of [0, 1]) {
    const givens = new Int8Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let free = badR[y] === 1 || badC[x] === 1;
        if (!free && expand) {
          free =
            badR[Math.max(0, y - 1)] === 1 ||
            badR[Math.min(H - 1, y + 1)] === 1 ||
            badC[Math.max(0, x - 1)] === 1 ||
            badC[Math.min(W - 1, x + 1)] === 1;
        }
        if (!free) givens[y * W + x] = grid01[y * W + x] ? 1 : 2;
      }
    }
    const before = solver.workUsed();
    const solved = solver.solve(before + 60000, 40000, 15000, givens);
    if (solved) return solved;
    // A wandering first attempt means the seed grid is structurally wrong;
    // a second, wider attempt would wander too. Only retry when the first
    // attempt contradicted cheaply.
    if (solver.workUsed() - before > 20000) break;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Instance driver.
// ---------------------------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    W,
    H,
    rows: lines.slice(1, 1 + H).map(clue),
    cols: lines.slice(1 + H, 1 + H + W).map(clue),
  };
}

function gridText(grid, W, H) {
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    const base = y * W;
    for (let x = 0; x < W; x++) s += grid[base + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// Deterministic effort budgets, in line solves per puzzle for the exact
// solver. Probing does nearly all its work; the caps exist only so a
// pathological draw degrades to a format-valid answer instead of running on.
const LINE_CAP = 6000000;
const ROOT_PROBE_BUDGET = 2500000;
const NODE_PROBE_BUDGET = 600000;
// Fixed restart budget for the greedy large-puzzle strategy.
const GREEDY_ATTEMPTS = 800;

// The finisher: given a BP result, walk a ladder of clamp sets (tightest
// first, then looser, then with the least-confident clamps dropped) and let
// the exact solver complete each one, with a bounded work budget per attempt.
// Returns a solved grid or null.
function finishWithLadder(solver, W, H, bp, attemptCap, maxAttempts, maxTotalWork) {
  const big = W * H > 2500;
  const ATTEMPT_CAP = attemptCap ?? 120000;
  const LADDER_ROOT_PROBE = big ? 60000 : 200000;
  const LADDER_NODE_PROBE = big ? 20000 : 80000;
  const startWork = solver.workUsed();
  const givensFor = (scopeGood, threshold) => {
    const givens = new Int8Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (scopeGood && (bp.badRows[y] || bp.badCols[x])) continue;
        const i = y * W + x;
        const b = bp.belief[i];
        if (b >= threshold) givens[i] = FILLED;
        else if (b <= 1 - threshold) givens[i] = EMPTY;
      }
    }
    return givens;
  };
  const attempts = [];
  for (const scopeGood of [true, false]) {
    for (const threshold of [0.999, 0.99, 0.95, 0.9, 0.75, 0.5]) {
      attempts.push(givensFor(scopeGood, threshold));
    }
  }
  // Unclamp ladder: from the fullest good-scope set, drop the
  // least-confident clamps in steps.
  const full = givensFor(true, 0.5);
  const clamped = [];
  for (let i = 0; i < W * H; i++) {
    if (full[i] !== UNKNOWN) clamped.push([Math.abs(bp.belief[i] - 0.5), i]);
  }
  clamped.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  for (const dropFrac of [0.1, 0.25, 0.5]) {
    const g = full.slice();
    const n = Math.floor(clamped.length * dropFrac);
    for (let k = 0; k < n; k++) g[clamped[k][1]] = UNKNOWN;
    attempts.push(g);
  }
  let tried = 0;
  for (const givens of attempts) {
    if (maxAttempts !== undefined && tried++ >= maxAttempts) break;
    // Total ladder budget: attempts that wander instead of contradicting
    // fast (they exist — one unseen puzzle burned 1.3M work here) must not
    // eat the whole set's time budget.
    let cap = ATTEMPT_CAP;
    if (maxTotalWork !== undefined) {
      const remaining = maxTotalWork - (solver.workUsed() - startWork);
      if (remaining <= 0) break;
      cap = Math.min(cap, remaining);
    }
    const solved = solver.solve(
      solver.workUsed() + cap,
      LADDER_ROOT_PROBE,
      LADDER_NODE_PROBE,
      givens,
    );
    if (solved) return solved;
  }
  return null;
}

function bpGrid(bp, W, H) {
  const grid = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) grid[i] = bp.rounded[i] === 1 ? FILLED : EMPTY;
  return grid;
}

function solveInstance(text) {
  const { W, H, rows, cols } = readPuzzle(text);
  let solved = null;
  if (W * H <= 900) {
    // Small tiers: the exact solver finishes these directly and quickly.
    const solver = makeSolver(W, H, rows, cols);
    solved = solver.solve(LINE_CAP, ROOT_PROBE_BUDGET, NODE_PROBE_BUDGET);
    if (!solved) solved = greedySolve(W, H, rows, cols, GREEDY_ATTEMPTS);
  } else {
    // Medium and large tiers: belief propagation first (300 rounds for the
    // largest tier, 100 elsewhere — see the note at the bpRun call below).
    // Its rounded grid either solves the puzzle outright or leaves a few
    // broken lines; the ladder finisher then clamps parts of the believed
    // region as givens for the exact solver. For the largest, sparsest puzzles where both
    // fail, simulated annealing over row placements (min-Hamming column
    // cost, belief-weighted start) is the hard-case engine, followed by an
    // exact repair around its best grid and a small guided search.
    const solver = makeSolver(W, H, rows, cols);
    // Largest tier (>2500 cells) gets 300 BP rounds: on sparse tier-4 draws
    // BP can settle into a wrong basin by round 100, and the extra rounds
    // let the best-round snapshot catch a better basin.
    const bp = bpRun(W, H, rows, cols, W * H > 2500 ? 300 : 100, 0.6, null, null);
    if (bp.bad === 0) {
      solved = bpGrid(bp, W, H);
    } else {
      solved =
        W * H > 2500
          ? finishWithLadder(solver, W, H, bp, 40000, undefined, 80000)
          : finishWithLadder(solver, W, H, bp, 120000, undefined, 400000);
      if (!solved && W * H > 2500) {
        const sa = saFinish(W, H, rows, cols, bp.belief, 45000);
        if (sa.cost === 0) {
          solved = Int8Array.from(sa.grid, (v) => (v ? FILLED : EMPTY));
        } else {
          solved = repairFromGrid(solver, W, H, rows, cols, sa.grid);
        }
      }
      if (!solved) {
        // Small guided search as a cheap backstop: follow the beliefs as
        // branch and value order with nothing hard-clamped.
        solved = solver.solve(solver.workUsed() + 15000, 0, 0, null, bp.belief);
      }
      if (!solved) solved = greedySolve(W, H, rows, cols, GREEDY_ATTEMPTS);
    }
  }
  if (solved) return gridText(solved, W, H);
  // Fallback (never expected on this generator's puzzles): still answer in format.
  return gridText(new Int8Array(W * H), W, H);
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  let text;
  try {
    text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  let answer;
  try {
    answer = solveInstance(text);
  } catch {
    // A malformed puzzle must not sink the whole set: answer its size, all empty.
    try {
      const [W, H] = text.trim().split('\n')[0].split(' ').map(Number);
      answer = Array.from({ length: H }, () => '.'.repeat(W)).join('\n') + '\n';
    } catch {
      continue;
    }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), answer);
}
