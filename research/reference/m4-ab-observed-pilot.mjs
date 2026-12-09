import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {performance} from "node:perf_hooks";
import {createInterface} from "node:readline";
import {fileURLToPath} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {initialize, sealWorkBudget} from "./freeze-budget-v1.mjs";
import {quantize} from "./freeze-decision-v1.mjs";
import {countTape, evaluate, layout, work} from "./math-comparators-v0.2.mjs";
import {relationGraph, replay} from "./math-parallel-pilot-v0.8.mjs";

const started = performance.now();
const checkTime = () => assert(performance.now() - started <= 300_000, "CPU cap exceeded");
const digest = value => createHash("sha256").update(canonical(value)).digest("hex");
const [, , option, expectedReport] = process.argv;
assert(process.argv.length === 2 || process.argv.length === 4 && option === "--verify");
const fixture = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-088.json", import.meta.url), "utf8"));
const arch = layout("ER", 64);
const seeds = [11, 23, 47];
const training = [], support = [], heldout = {seen: [], search: []};
const hash = createHash("sha256");
for await (const line of createInterface({input: process.stdin, crlfDelay: Infinity})) {
  hash.update(line).update("\n");
  const {manifest, observations} = JSON.parse(line);
  const index = Number(manifest.id.split("-").at(-1));
  const row = {...observations[0], g: manifest.reset};
  if (manifest.split === "train" && index < 8) {
    const capture = `support-${index}`;
    support.push({...row, capture, revision: `${capture}-1`, cluster: row.g, rho: 1, importance: 1});
  } else if (manifest.split === "train" && index < 40) {
    training.push(row);
  } else if (manifest.split === "train" && index < 168) {
    heldout.seen.push(row);
  } else if (manifest.split === "search" && index < 128) {
    heldout.search.push(row);
  }
}
const fixtureDigest = hash.digest("hex");
assert.equal(fixtureDigest, fixture.fixture_sha256);
assert.deepEqual([support.length, training.length, heldout.seen.length, heldout.search.length], [8, 32, 128, 128]);
assert.equal(new Set([...support, ...training, ...heldout.seen, ...heldout.search].map(row => row.g)).size, 296);
const observed = support.filter(row => row.y !== null);
const prior = Array.from({length: 5}, (_, y) => 0.01 + 0.95 * (1 + observed.filter(row => row.y === y).length) / (5 + observed.length));
const train = training.map(row => ({query: {...row, p0: prior}, rows: support}));
const tests = [...heldout.seen, ...heldout.search].map(row => ({query: {...row, p0: prior}, rows: support}));
const common = ({query, rows}) => ({...query, support: rows.map(({x, y, g}) => ({x, y, g}))});
const timeline = rows => rows.map((_, index) => rows.slice(0, index + 1));
const structure = (params, rows) => replay(params, timeline(rows)).at(-1);

function summarize(forecasts, queries) {
  let sumBrier = 0, sumNll = 0, known = 0, accepted = 0, acceptedKnown = 0, wrongKnown = 0;
  const adequate = observed.length >= 2 && 4 * observed.length >= 3 * support.length;
  for (const [i, p] of forecasts.entries()) {
    const mass = quantize(p);
    const top = mass.reduce((best, value, y) => value > mass[best] ? y : best, 0);
    const accept = adequate && 5n * mass[top] >= 3n * 65536n;
    if (accept) accepted++;
    const {y} = queries[i].query;
    if (y === null) continue;
    known++;
    sumBrier += p.reduce((loss, value, k) => loss + (value - Number(k === y)) ** 2, 0);
    sumNll -= Math.log(p[y]);
    if (accept) {
      acceptedKnown++;
      wrongKnown += Number(y !== top);
    }
  }
  assert(known > 0);
  return {queries: queries.length, known, brier: sumBrier / known, nll: sumNll / known, accepted, acceptedKnown, wrongKnown};
}

function evaluation(forecasts) {
  return {seen: summarize(forecasts.slice(0, 128), tests.slice(0, 128)),
    search: summarize(forecasts.slice(128), tests.slice(128))};
}

const baselineTool = fileURLToPath(new URL("../runtime/m4-observed-controls.py", import.meta.url));
const unitRun = spawnSync(process.env.PYTHON ?? "python3", [baselineTool, "--pilot-predict"], {
  input: JSON.stringify({train: [...support, ...training].map(({x, y}) => ({x, y})), queries: tests.map(item => item.query.x)}),
  encoding: "utf8", timeout: 30_000, env: {...process.env, PYTHONDONTWRITEBYTECODE: "1"},
});
if (unitRun.error) throw unitRun.error;
assert.equal(unitRun.status, 0, unitRun.stderr);
const {predictions, ...unitBudget} = JSON.parse(unitRun.stdout);
assert.equal(predictions.length, tests.length);
const unit = {...unitBudget, ...evaluation(predictions)};
const badIndex = support.findIndex(row => row.y !== null);
assert(badIndex >= 0);
const dirtyRows = support.map((row, i) => i === badIndex ? {...row, y: (row.y + 1) % 5} : row);
const restoredRows = support.map((row, i) => i === badIndex ? {...row, revision: `${row.capture}-2`} : row);

const runs = [];
for (const seed of seeds) {
  const anchor = initialize(seed, "B");
  const anchored = structure(anchor, support);
  const fixed = train.map(item => ({...item, structure: anchored}));
  const sealed = sealWorkBudget(digest({fixtureDigest, train}), train.map(common), fixed, seed, {activeOnly: true});
  for (const kind of ["A", "B"]) {
    checkTime();
    const meter = sealed.meter(kind, 0);
    let params = kind === "A" ? initialize(seed, "A") : anchor;
    const objective = (p, grad) => sealed.evaluate(kind, p, grad);
    assert(meter.reserve(false) && meter.reserve(false), "reserve initial and final diagnostics");
    const initial = objective(params, false).loss;
    let steps = 0, terminal;
    while (true) {
      checkTime();
      const step = meter.step(params, objective);
      terminal = step.status;
      if (!step.accepted) break;
      params = step.params;
      steps++;
    }
    const trained = objective(params, false).loss;
    assert(meter.used <= meter.cap && trained <= initial && steps > 0);
    function forecast(rows) {
      const partition = kind === "B" ? structure(params, rows) : null;
      let cost = 0;
      const forecasts = tests.map(({query}) => {
        const labelFree = {...query, y: null};
        const tape = kind === "B" ? countTape(false) : null;
        const result = kind === "B"
          ? relationGraph(params, labelFree, rows, partition, false, tape, {activeOnly: true})
          : evaluate(arch, params, common({query: labelFree, rows}), {grad: false});
        cost += work(tape?.cost ?? result.cost);
        return result.p;
      });
      return {forecasts, readWork: cost, activeSlots: partition?.slots.length ?? 36};
    }
    const clean = forecast(support), dirty = forecast(dirtyRows), restored = forecast(restoredRows);
    const maxRepairError = Math.max(...restored.forecasts.flatMap((row, i) => row.map((p, j) => Math.abs(p - clean.forecasts[i][j]))));
    assert(maxRepairError <= 1e-12);
    const primary = evaluation(clean.forecasts), fault = evaluation(dirty.forecasts), repair = evaluation(restored.forecasts);
    runs.push({seed, kind, planDigest: sealed.binding, training: {cap: meter.cap, spent: meter.used, steps,
      forward: meter.forward, gradient: meter.gradient, terminal, initial, trained},
    primary, correction: {fault, repair, maxRepairError, readWork: {clean: clean.readWork, dirty: dirty.readWork,
      restored: restored.readWork}, activeSlots: clean.activeSlots,
    recovery: Object.fromEntries(Object.keys(primary).map(key => [key, fault[key].brier - repair[key].brier]))}});
  }
}

const median = (kind, scope) => runs.filter(run => run.kind === kind).map(run => run.primary[scope].brier).sort((a, b) => a - b)[1];
const comparisons = Object.fromEntries(Object.keys(heldout).map(scope => [scope, {A: median("A", scope), B: median("B", scope), unit: unit[scope].brier}]));
const keepB = Object.values(comparisons).every(({A, B, unit}) => B <= A + 0.02 && B <= unit + 0.02);
checkTime();
const report = {run: "089", fixtureDigest, support: support.length, observedSupport: observed.length,
  train: training.length, observedTrain: training.filter(row => row.y !== null).length, correctedCapture: support[badIndex].capture,
  unit, comparisons, keepB, runs};
if (expectedReport) {
  const comparable = value => JSON.parse(JSON.stringify(value, (_, field) => typeof field === "number" &&
    !Number.isInteger(field) ? Number(field.toFixed(10)) : field));
  assert.deepEqual(comparable(report), comparable(JSON.parse(readFileSync(expectedReport, "utf8"))));
} else {
  console.log(JSON.stringify(report, null, 2));
}
