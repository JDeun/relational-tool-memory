import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {performance} from "node:perf_hooks";
import {fileURLToPath} from "node:url";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {initialize, sealWorkBudget} from "../reference/freeze-budget-v1.mjs";
import {quantize} from "../reference/freeze-decision-v1.mjs";
import {C, shapes} from "../reference/math-backward-v0.2.mjs";
import {budgetRows} from "../reference/math-parallel-pilot-v0.7.mjs";
import {replay} from "../reference/math-parallel-pilot-v0.8.mjs";
import {pilotViews} from "../reference/m4-pilot-views.mjs";

const started = performance.now();
const [, , device = "cpu", mode, expectedReport] = process.argv;
assert(["cpu", "cuda"].includes(device) && (process.argv.length <= 3 || process.argv.length === 5 && mode === "--verify"));
const digest = value => createHash("sha256").update(canonical(value)).digest("hex");
const {fixtureDigest, support, training, prior, counts} = await pilotViews(process.stdin, {allCalls: true});
const archived = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-089.json", import.meta.url), "utf8"));
assert.equal(fixtureDigest, archived.fixtureDigest);
const totalKnown = rows => rows.reduce((n, entry) => n + entry.slice(0, 5).reduce((a, b) => a + b, 0), 0);
const totalCalls = rows => rows.reduce((n, entry) => n + entry.reduce((a, b) => a + b, 0), 0);
const state = x => x.reduce((n, value) => 2 * n + value - 2, 0);
const bits = n => Array.from({length: 9}, (_, i) => 2 + (n >> (8 - i) & 1));
const empty = () => Array.from({length: 512}, () => Array(6).fill(0));
const sentinel = empty();
for (const {x, y} of training) sentinel[state(x)][y ?? 5]++;
const heldFamily = 15;
const familyRows = selected => counts.train.map((row, i) => (i >> 5 === heldFamily) === selected ? row : Array(6).fill(0));
const matchedSupport = support.filter(row => state(row.x) >> 5 !== heldFamily);
assert.equal(matchedSupport.length, 7);
const matchedKnown = matchedSupport.filter(row => row.y !== null);
const matchedPrior = Array.from({length: 5}, (_, y) => 0.01 + 0.95 * (1 + matchedKnown.filter(row => row.y === y).length) / (5 + matchedKnown.length));
const cohorts = {
  sentinel: {train: sentinel, prior, support},
  search: {train: counts.train, test: counts.search, prior, support},
  matched: {train: familyRows(false), test: familyRows(true), prior: matchedPrior, support: matchedSupport},
};
assert.deepEqual([totalCalls(cohorts.search.train), totalCalls(cohorts.search.test), totalCalls(cohorts.matched.test)],
  [65408, 65536, 8176]);

const structure = (params, rows) => replay(params, rows.map((_, i) => rows.slice(0, i + 1))).at(-1);
function seal(rows, groups, seed, membership, identity) {
  const a = groups.map(query => ({...query, support: rows.map(({x, y, g}) => ({x, y, g}))}));
  const b = groups.map(query => ({query, rows, structure: membership}));
  return sealWorkBudget(identity, a, b, seed, {activeOnly: true});
}

function budgetForCompleteQueries(cohort, seed, membership) {
  // Complete queries traverse the same tape. The one-to-two delta excludes the fixed objective overhead.
  const sample = cohort.train.flatMap((entry, stateId) => entry.slice(0, 5).map((n, y) => n && {x: bits(stateId), y})).filter(Boolean).slice(0, 2)
    .map((row, i) => ({...row, g: `cost-shape-${i}`, p0: cohort.prior}));
  assert(sample.length === 2 && cohort.support.every(row => row.x.every(x => x === 2 || x === 3)));
  const identity = digest({fixtureDigest, prior: cohort.prior, rows: cohort.support, counts: cohort.train});
  const one = seal(cohort.support, sample.slice(0, 1), seed, membership, identity);
  const two = seal(cohort.support, sample, seed, membership, identity);
  const n = totalKnown(cohort.train);
  const F = plan => plan.F; const G = plan => plan.G;
  const extend = (kind, pick) => pick(one[kind]) + (n - 1) * (pick(two[kind]) - pick(one[kind]));
  const a = {forward: extend("a", F), gradient: extend("a", G)};
  const b = {forward: extend("b", F), gradient: extend("b", G)};
  const cap = 32 * (a.forward + a.gradient);
  assert([cap, ...Object.values(a), ...Object.values(b)].every(Number.isSafeInteger));
  return {a, b, cap, binding: digest({identity, seed, membership, a, b, cap})};
}

const cases = [];
for (const [scope, cohort] of Object.entries(cohorts)) {
  for (const seed of [11, 23, 47]) {
    const membership = structure(initialize(seed, "B"), cohort.support);
    const plan = budgetForCompleteQueries(cohort, seed, membership);
    if (scope === "sentinel") {
      const exact = seal(support, training.map(row => ({...row, p0: prior})), seed, membership, digest(training));
      assert.deepEqual([plan.a.forward, plan.a.gradient, plan.b.forward, plan.b.gradient, plan.cap],
        [exact.a.F, exact.a.G, exact.b.F, exact.b.G, exact.limits[0]]);
    }
    for (const kind of ["A", "B"]) cases.push({scope, seed, kind, params: initialize(seed, kind),
      structure: kind === "B" ? membership : undefined, cap: plan.cap, cost: plan[kind.toLowerCase()], planDigest: plan.binding});
  }
}

const weighted = Object.fromEntries(Object.entries(cohorts).map(([key, cohort]) => [key, {...cohort, support: budgetRows(cohort.support).rows}]));
const runtime = fileURLToPath(new URL("./m4_fit_torch.py", import.meta.url));
function child(stage, inputs, data) {
  const remaining = 300_000 - (performance.now() - started);
  assert(remaining > 0);
  const run = spawnSync(process.env.PYTHON ?? "python3", [runtime, stage, device], {
    input: JSON.stringify({constants: C, shapes, cases: inputs, cohorts: data}), encoding: "utf8",
    timeout: Math.floor(remaining), maxBuffer: 16 * 1024 ** 2, env: {...process.env, PYTHONDONTWRITEBYTECODE: "1"},
  });
  if (run.error) throw run.error;
  assert.equal(run.status, 0, run.stderr);
  return JSON.parse(run.stdout);
}

const fitted = child("fit", cases, weighted);
const sentinelChecks = [];
const learned = [];
for (const [i, item] of cases.entries()) {
  const result = fitted[i];
  if (item.scope === "sentinel") {
    const ref = archived.runs.find(run => run.seed === item.seed && run.kind === item.kind).training;
    for (const key of ["cap", "spent", "steps", "forward", "gradient", "terminal"]) assert.equal(result.training[key], ref[key]);
    const error = Math.max(...["initial", "trained"].map(key => Math.abs(result.training[key] - ref[key])));
    assert(error <= 1e-8);
    sentinelChecks.push({seed: item.seed, kind: item.kind, error});
  } else {
    learned.push({...item, ...result, structure: item.kind === "B" ? structure(result.params, cohorts[item.scope].support) : undefined});
  }
}
const data = {search: weighted.search, matched: weighted.matched};
const predictions = child("read", learned, data);

function score(forecasts, cohort) {
  let totalBrier = 0, totalNll = 0, known = 0, accepted = 0, wrong = 0;
  const ready = cohort.support.filter(row => row.y !== null).length;
  assert(forecasts.length === cohort.test.length);
  for (const [i, p] of forecasts.entries()) {
    const mass = quantize(p);
    const top = mass.reduce((best, value, y) => value > mass[best] ? y : best, 0);
    const accept = ready >= 2 && 4 * ready >= 3 * cohort.support.length && 5n * mass[top] >= 3n * 65536n;
    for (const [y, count] of cohort.test[i].slice(0, 5).entries()) {
      known += count;
      totalBrier += count * p.reduce((sum, value, k) => sum + (value - Number(k === y)) ** 2, 0);
      totalNll -= count * Math.log(p[y]);
      if (accept) {
        accepted += count;
        if (y !== top) wrong += count;
      }
    }
  }
  return {calls: totalCalls(cohort.test), known, brier: totalBrier / known, nll: totalNll / known,
    observedCoverage: accepted / known, observedRisk: accepted ? wrong / accepted : null};
}

const runs = learned.map(({scope, seed, kind, training: fit, planDigest, structure: slots}, i) => ({scope, seed, kind,
  planDigest, training: fit, activeSlots: slots?.slots.length ?? 36, score: score(predictions.forecasts[i], data[scope])}));
const comparisons = Object.fromEntries(Object.entries(data).map(([scope, cohort]) => {
  const median = kind => runs.filter(row => row.scope === scope && row.kind === kind).map(row => row.score.brier).sort((a, b) => a - b)[1];
  return [scope, {A: median("A"), B: median("B"), unit: score(predictions.unit[scope], cohort),
    support: cohort.support.length, trainCalls: totalCalls(cohort.train), observedTrain: totalKnown(cohort.train)}];
}));
const keepB = Object.values(comparisons).every(({A, B, unit}) => B <= A + 0.02 && B <= unit.brier + 0.02);
assert(performance.now() - started <= 300_000);
const report = {run: "091", fixtureDigest, device, heldFamily, sentinelChecks, comparisons, keepB, runs};
if (expectedReport) {
  const comparable = value => JSON.parse(JSON.stringify(value, (_, field) => typeof field === "number" &&
    !Number.isInteger(field) ? Number(field.toFixed(9)) : field));
  assert.deepEqual(comparable(report), comparable(JSON.parse(readFileSync(expectedReport, "utf8"))));
} else {
  console.log(JSON.stringify(report, null, 2));
}
