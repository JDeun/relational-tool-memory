import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {performance} from "node:perf_hooks";
import process from "node:process";
import {fileURLToPath} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {initialize, sealWorkBudget} from "./freeze-budget-v1.mjs";
import {C, shapes} from "./math-backward-v0.2.mjs";
import {budgetRows} from "./math-parallel-pilot-v0.7.mjs";
import {replay} from "./math-parallel-pilot-v0.8.mjs";

const started = performance.now();
const [, , option, expectedReport] = process.argv;
assert(process.argv.length === 2 || process.argv.length === 3 && option === "--fixture" ||
  process.argv.length === 4 && option === "--verify");
const digest = value => createHash("sha256").update(canonical(value)).digest("hex");
const bit = (value, i) => (value >> i) & 1;
const label = y => y ? 4 : 0;
const prior = [.485, .01, .01, .01, .485];
const query = n => ({x: [2, 2, 2 + bit(n, 1), 2 + bit(n, 0), 3, 2, 2, 2, 2], p0: prior});
const queries = [0, 1, 2].map(query);
const supports = (pattern, corrected = false) => Array.from({length: 4}, (_, i) => ({capture: `s-${i}`,
  revision: `s-${i}-${corrected && i === 0 ? 2 : 1}`, cluster: `s-${i}`, g: `s-${i}`, rho: 1, importance: 1,
  x: [2 + bit(i, 1), 2 + bit(i, 0), 2, 2, 2, 2, 2, 2, 2], y: label(bit(pattern, i))}));
const histories = Array.from({length: 16}, (_, n) => supports(n));
const byCount = Array.from({length: 5}, () => [0, 0]);
const correlations = Array(3).fill(0), squared = Array(3).fill(0);
const counts = histories.map(() => queries.map(() => Array(5).fill(0)));
const count = pattern => histories[pattern].filter(row => row.y === 4).length;
function interaction(pattern) {
  return (bit(pattern, 0) + (1 - bit(pattern, 1)) - 1) * (bit(pattern, 2) + (1 - bit(pattern, 3)) - 1);
}

const examples = Array.from({length: 3072}, (_, i) => {
  const draw = createHash("sha256").update(`rtm/two-mode/093/${i}`).digest();
  const modes = [draw[0] & 1, draw[1] & 1];
  let pattern = 0;
  for (let j = 0; j < 4; j++) pattern |= (modes[bit(j, 1)] ^ bit(j, 0) ^ Number(draw[2 + j] < 16)) << j;
  const q = i % 3;
  const y = modes[0] ^ modes[1] ^ bit(q, 0) ^ bit(q, 1) ^ Number(draw[6] < 16);
  counts[pattern][q][label(y)]++;
  byCount[count(pattern)][y]++;
  const signal = interaction(pattern);
  correlations[q] += signal * (2 * y - 1);
  squared[q] += signal ** 2;
  return {pattern, query: {...queries[q], y: label(y), g: `episode-${i}`}};
});
const polarity = correlations.map(Math.sign);
assert(polarity.every(value => value !== 0));
const amplitude = correlations.reduce((a, b) => a + Math.abs(b), 0) / squared.reduce((a, b) => a + b, 0);
const phase = polarity.reduce((a, b) => a * b, 1);
const trainingDigest = digest(examples);
if (option === "--fixture") {
  console.log(JSON.stringify({trainingDigest, counts, histories, restored: histories.map((_, n) => supports(n, true)),
    distributions: [1 / 16, 1 / 8].map(noise => ({noise, weights: exactMass(noise)}))}));
  process.exit(0);
}
const structure = (params, rows) => replay(params, rows.map((_, i) => rows.slice(0, i + 1))).at(-1);
const bank = (params, kind, rows) => ({rows: budgetRows(rows).rows, structure: kind === "B" ? structure(params, rows) : undefined});
const cases = [];
for (const seed of [11, 23, 47]) {
  const anchor = initialize(seed, "B");
  const memberships = histories.map(rows => structure(anchor, rows));
  const a = examples.map(({query, pattern}) => ({...query, support: histories[pattern].map(({x, y, g}) => ({x, y, g}))}));
  const b = examples.map(({query, pattern}) => ({query, rows: histories[pattern], structure: memberships[pattern]}));
  const plan = sealWorkBudget(trainingDigest, a, b, seed, {activeOnly: true});
  for (const arm of ["A", "B", "episodic"]) {
    const kind = arm === "A" ? "A" : "B";
    const params = initialize(seed, kind);
    const cost = kind === "A" ? plan.a : plan.b;
    cases.push({seed, arm, kind, params, cap: plan.limits[0], cost: {forward: cost.F, gradient: cost.G},
      planDigest: plan.binding, banks: histories.map(rows => bank(params, kind, rows))});
  }
}

const script = fileURLToPath(new URL("../runtime/two_mode_fit.py", import.meta.url));
function invoke(stage, current) {
  const remaining = 300_000 - (performance.now() - started);
  assert(remaining > 0);
  const child = spawnSync(process.env.PYTHON ?? "python3", [script, stage], {encoding: "utf8",
    input: JSON.stringify({constants: C, shapes, counts, queries, query: query(3), cases: current}),
    env: {...process.env, PYTHONDONTWRITEBYTECODE: "1"}, timeout: Math.floor(remaining), maxBuffer: 10 * 1024 ** 2});
  if (child.error) throw child.error;
  assert.equal(child.status, 0, child.stderr);
  return JSON.parse(child.stdout);
}

const learned = invoke("fit", cases);
const evaluated = invoke("read", cases.map(({kind, arm}, i) => ({kind, arm, params: learned[i].params,
  banks: [...histories, ...histories.map((_, n) => supports(n, true))].map(rows => bank(learned[i].params, kind, rows))})));

function exactMass(noise) {
  return histories.map((_, pattern) => {
    const total = [0, 0];
    for (let hidden = 0; hidden < 4; hidden++) {
      let mass = 1 / 4;
      for (let i = 0; i < 4; i++) mass *= (bit(hidden, bit(i, 1)) ^ bit(i, 0)) === bit(pattern, i) ? 1 - noise : noise;
      const y = bit(hidden, 0) ^ bit(hidden, 1);
      total[y] += mass * (1 - noise);
      total[y ^ 1] += mass * noise;
    }
    return total;
  });
}
const binary = p => [1 - p, 0, 0, 0, p];
function brier(p, y) {
  return p.reduce((sum, value, k) => sum + (value - Number(k === label(y))) ** 2, 0);
}
const score = (ps, weights) => ps.reduce((sum, p, i) => sum + weights[i][0] * brier(p, 0) + weights[i][1] * brier(p, 1), 0);
const countControl = histories.map((_, pattern) => {
  const [ok, fail] = byCount[count(pattern)];
  return binary((fail + 1) / (ok + fail + 2));
});
const phaseControl = histories.map((_, pattern) => binary(0.5 + 0.5 * amplitude * phase * interaction(pattern)));
const splits = [1 / 16, 1 / 8].map(noise => {
  const weights = exactMass(noise);
  assert.equal(weights.flat().reduce((a, b) => a + b, 0), 1);
  const countMass = Array.from({length: 5}, () => [0, 0]);
  for (const [pattern, [ok, fail]] of weights.entries()) {
    countMass[count(pattern)][0] += ok;
    countMass[count(pattern)][1] += fail;
  }
  assert(countMass.every(([ok, fail]) => ok === fail), "support counts carry no target information");
  const oracle = weights.map(([ok, fail]) => binary(fail / (ok + fail)));
  const oracleBrier = score(oracle, weights);
  const agreement = noise ** 2 + (1 - noise) ** 2;
  assert(Math.abs(oracleBrier - 0.5 * (1 - (1 - 2 * noise) ** 6 / agreement ** 2)) <= 1e-14);
  const runs = cases.map(({seed, arm, planDigest}, i) => {
    const clean = evaluated[i].slice(0, 16);
    const restored = evaluated[i].slice(16);
    const repairError = Math.max(...restored.flatMap((p, j) => p.map((v, k) => Math.abs(v - clean[j][k]))));
    assert(repairError <= 1e-12);
    const dirty = clean.map((_, j) => clean[j ^ 1]);
    return {seed, arm, planDigest, brier: score(clean, weights), dirty: score(dirty, weights),
      restored: score(restored, weights), repairError};
  });
  const median = arm => runs.filter(row => row.arm === arm).map(row => row.brier).sort((a, b) => a - b)[1];
  return {noise, count: score(countControl, weights), phase: score(phaseControl, weights), oracle: oracleBrier,
    phaseDirty: score(phaseControl.map((_, j) => phaseControl[j ^ 1]), weights),
    A: median("A"), B: median("B"), episodic: median("episodic"), runs};
});
const keepB = splits.every(row => row.count - row.B >= 0.05 && row.B <= row.phase + 0.02);
const keepRelation = splits.every(row => row.episodic - row.B >= 0.01);
const training = cases.map(({seed, arm, planDigest}, i) => ({seed, arm, planDigest, ...learned[i].training}));
assert(performance.now() - started <= 300_000);
const report = {run: "093", trainingDigest, trainEpisodes: examples.length, polarity, amplitude, keepB, keepRelation, splits, training};
if (expectedReport) {
  const comparable = value => JSON.parse(JSON.stringify(value, (_, field) => typeof field === "number" &&
    !Number.isInteger(field) ? Number(field.toFixed(9)) : field));
  assert.deepEqual(comparable(report), comparable(JSON.parse(readFileSync(expectedReport, "utf8"))));
} else {
  console.log(JSON.stringify(report, null, 2));
}
