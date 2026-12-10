import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {performance} from "node:perf_hooks";
import {initialize} from "./freeze-budget-v1.mjs";
import {budgetRows, weightedForward} from "./math-parallel-pilot-v0.7.mjs";
import {relationGraph, replay} from "./math-parallel-pilot-v0.8.mjs";

const start = performance.now();
const seeds = [11, 23, 47];
const marginal = [0, 0, 1, 1];
const identity = [0, 1, 2, 3], cross = [2, 3, 0, 1];
const queries = [0, 1].map(y => ({x: [3, 2, 2, 2, 2, 2, 2, 2, y + 2], p0: Array(5).fill(0.2), y: null}));
const shape = p => [p, 1 - p, 0, 0, 0];
const distance = (a, b) => a.reduce((sum, x, i) => sum + (x - b[i]) ** 2, 0);
const difference = (a, b) => Math.max(...a.map((x, i) => Math.abs(x - b[i])));

function permutations(xs) {
  return xs.length === 0 ? [[]] : xs.flatMap((x, i) => permutations(xs.filter((_, j) => i !== j))
    .map(remaining => [x, ...remaining]));
}

function snapshot(pairing, version = 1) {
  return [0, 1].flatMap(role => marginal.map((y, i) => {
    const capture = `stage-${role}-${i}`;
    const g = `pair-${role === 0 ? i : pairing.indexOf(i)}`;
    return {capture, revision: `${capture}-${role === 0 ? 1 : version}`, g, cluster: g, rho: 1, importance: 1,
      x: [role + 2, 2, 2, 2, 2, 2, 2, 2, 2], y};
  }));
}

function admitted(rows) {
  const view = budgetRows(rows);
  assert(view.clusters === 4 && view.mass === 4 && view.rows.every(row => row.w === 0.5));
  return view.rows.map(({revision, x, y, w}) => ({revision, x, y, w}))
    .sort((a, b) => a.revision.localeCompare(b.revision));
}

function direct(rows) {
  const left = rows.filter(row => row.x[0] === 2);
  const right = new Map(rows.filter(row => row.x[0] === 3).map(row => [row.g, row.y]));
  assert(left.length === 4 && right.size === 4);
  return [0, 1].map(y => shape(left.filter(row => row.y === y && right.get(row.g) === 0).length / 2));
}

const pairings = permutations(identity);
const alternatives = pairings.map(pairing => snapshot(pairing));
const initial = alternatives[0];
const projected = admitted(initial);
const forecasts = alternatives.map((rows, i) => {
  assert.deepEqual(admitted(rows), projected);
  const prediction = direct(rows);
  for (const y of [0, 1]) {
    const paired = pairings[i].filter((_, j) => marginal[j] === y);
    assert.deepEqual(prediction[y], shape(paired.reduce((sum, j) => sum + Number(marginal[j] === 0), 0) / 2));
  }
  return prediction;
});
const diagonals = [direct(initial), direct(snapshot(cross))];
const midpoint = diagonals[0].map((p, i) => p.map((x, j) => (x + diagonals[1][i][j]) / 2));
const meanRegret = (p, q) => (distance(p[0], q[0]) + distance(p[1], q[1])) / 2;
const minimaxRegret = meanRegret(diagonals[0], diagonals[1]) / 4;
assert(diagonals.every(rows => meanRegret(midpoint, rows) === minimaxRegret));

const corrected = [initial, snapshot(cross, 2), snapshot(identity, 3)];
const sham = [initial, snapshot(identity, 2), snapshot(identity, 3)];
corrected.forEach((rows, i) => assert.deepEqual(admitted(rows), admitted(sham[i])));
const directDelta = direct(corrected[1]).map((p, i) => difference(p, diagonals[0][i]));
const directRestore = direct(corrected[2]).map((p, i) => difference(p, diagonals[0][i]));

const inputs = [];
for (const kind of ["A", "B"]) for (const seed of seeds) {
  const params = initialize(seed, kind);
  const a = rows => queries.map(q => weightedForward(params, q, rows, "A", false));
  const b = (rows, state) => queries.map(q => relationGraph(params, q, rows, state, false, undefined, {activeOnly: true}));
  const single = rows => kind === "A" ? a(rows) : b(rows, replay(params, [rows])[0]);
  const sequence = views => kind === "A" ? views.map(a) : replay(params, views).map((state, i) => b(views[i], state));
  const base = single(initial);
  const fields = ["mE", "mR", "p"];
  const compare = (first, second, field) => Math.max(...first.map((row, i) => difference(row[field], second[i][field])));
  const observations = alternatives.map(single);
  const path = sequence(corrected), control = sequence(sham);
  const decisions = Object.fromEntries(fields.map(field => [field, Math.max(...observations.map(rows => compare(rows, base, field)))]));
  const correctionGap = path.map((rows, i) => compare(rows, control[i], "p"));
  const regret = Math.max(...diagonals.map(rows => meanRegret(base.map(row => row.p), rows)));
  inputs.push({kind, seed, maxDifferences: decisions, correctionGap, worstExtremeRegret: regret});
}

const keep = alternatives.length === 24 && minimaxRegret === 0.5 && directDelta.every(value => value === 1)
  && directRestore.every(value => value === 0) && inputs.every(row =>
    Object.values(row.maxDifferences).every(gap => gap <= 1e-12) && row.correctionGap.every(gap => gap <= 1e-12));
assert(performance.now() - start <= 30_000);
const round = (_, value) => typeof value === "number" ? Number(value.toFixed(13)) : value;
const output = JSON.stringify({run: "142", pairings: pairings.length, directPatterns: new Set(forecasts.map(p => JSON.stringify(p))).size,
  minimaxRegret, directDelta, directRestore, inputs, keep}, round, 2) + "\n";
const args = process.argv.slice(2);
if (args.length === 2 && args[0] === "--verify") assert.equal(output, readFileSync(args[1], "utf8"));
else {
  assert.equal(args.length, 0, "usage: m4-pairing-invariance.mjs [--verify REPORT]");
  process.stdout.write(output);
}
