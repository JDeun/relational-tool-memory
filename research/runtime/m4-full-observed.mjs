import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import {readFileSync, writeFileSync} from "node:fs";
import {performance} from "node:perf_hooks";
import {fileURLToPath} from "node:url";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {initialize, sealWorkBudget} from "../reference/freeze-budget-v1.mjs";
import {quantize} from "../reference/freeze-decision-v1.mjs";
import {calls, captureCategories, families, plannedGroup, size} from "../reference/freeze-environment-v1.mjs";
import {C, shapes} from "../reference/math-backward-v0.2.mjs";
import {budgetRows} from "../reference/math-parallel-pilot-v0.7.mjs";
import {replay} from "../reference/math-parallel-pilot-v0.8.mjs";
import {pilotViews} from "../reference/m4-pilot-views.mjs";
import {STATUS} from "../reference/outcome-transfer-v0.1.mjs";
import {targetedProbe} from "./m4-targeted-probe.mjs";

const started = performance.now();
const [, , device = "cpu", ...options] = process.argv;
const ablation = options[0] === "--memory-ablation";
const unitPrior = options[0] === "--unit-prior";
if (ablation || unitPrior) options.shift();
const expectedReport = unitPrior ? undefined : options[1];
const [forecastMode, forecastFile] = unitPrior ? options : options.slice(2);
const bridgeExport = unitPrior && forecastMode === "--export-bridge" && forecastFile;
const probeCounts = ["--probe-counts", "--verify-probe-counts"].includes(forecastMode);
const probeMode = device === "cpu" && unitPrior && forecastFile &&
  (probeCounts || ["--targeted-probe", "--verify-targeted-probe"].includes(forecastMode));
const forecastCommand = forecastFile && ["--export-forecasts", "--verify-forecasts"].includes(forecastMode);
assert(["cpu", "cuda"].includes(device) && (unitPrior ? options.length === 2 && (forecastCommand || bridgeExport || probeMode)
  : options.length === 0 || options[0] === "--verify" && expectedReport
    && (options.length === 2 || options.length === 4 && !ablation && forecastCommand)));
const digest = value => createHash("sha256").update(canonical(value)).digest("hex");
const {fixtureDigest, support, training, prior, counts, searchGroups} = await pilotViews(process.stdin, {allCalls: true});
const archived = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-089.json", import.meta.url), "utf8"));
assert.equal(fixtureDigest, archived.fixtureDigest);
const totalKnown = rows => rows.reduce((n, entry) => n + entry.slice(0, 5).reduce((a, b) => a + b, 0), 0);
const totalCalls = rows => rows.reduce((n, entry) => n + entry.reduce((a, b) => a + b, 0), 0);
const state = x => x.reduce((n, value) => 2 * n + value - 2, 0);
const bits = n => Array.from({length: 9}, (_, i) => 2 + (n >> (8 - i) & 1));
const empty = () => Array.from({length: 512}, () => Array(6).fill(0));
const arms = {full: undefined, episodic_only: [1, 0], no_memory: [0, 0]};

function freshEvidence(scope, split, indices) {
  const test = empty();
  const resets = new Set();
  const labels = Object.keys(STATUS);
  for (const index of indices) {
    const seed = createHash("sha256").update(`rtm/m4-pilot/092/${scope}/${index}`).digest("hex");
    const group = plannedGroup(split, index, seed);
    resets.add(group.manifest.reset);
    for (let call = 0; call < calls; call++) {
      const {status} = group.evaluate(call);
      const label = status === null ? 5 : labels.indexOf(status);
      assert(label >= 0);
      test[state(captureCategories(group.capture(call)))][label]++;
    }
  }
  assert.equal(resets.size, indices.length);
  return {test, digest: digest({resets: [...resets], test})};
}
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
const fresh = {};
if (ablation) {
  const width = families.train.length, offset = families.train.indexOf(heldFamily);
  assert(offset >= 0);
  const selections = {search: ["search", Array.from({length: size.search}, (_, i) => i)],
    matched: ["train", Array.from({length: size.train / width}, (_, i) => width * i + offset)]};
  for (const [scope, [split, indices]] of Object.entries(selections)) {
    const replacement = freshEvidence(scope, split, indices);
    cohorts[scope].test = replacement.test;
    fresh[scope] = replacement.digest;
  }
}

const structure = (params, rows) => replay(params, rows.map((_, i) => rows.slice(0, i + 1))).at(-1);
function seal(rows, groups, seed, membership, identity) {
  const a = groups.map(query => ({...query, support: rows.map(({x, y, g}) => ({x, y, g}))}));
  const b = groups.map(query => ({query, rows, structure: membership}));
  return sealWorkBudget(identity, a, b, seed, {activeOnly: true});
}

function budgetForCompleteQueries(cohort, seed, membership) {
  // Complete queries traverse the same tape. The one-to-two delta excludes the fixed objective overhead.
  const sample = cohort.train.flatMap((entry, stateId) => entry.slice(0, 5)
    .map((n, y) => n && {x: bits(stateId), y, p0: cohort.priorByState?.[stateId] ?? cohort.prior})).filter(Boolean).slice(0, 2)
    .map((row, i) => ({...row, g: `cost-shape-${i}`}));
  assert(sample.length === 2 && cohort.support.every(row => row.x.every(x => x === 2 || x === 3)));
  const identity = digest({fixtureDigest, prior: cohort.priorByState ?? cohort.prior, rows: cohort.support, counts: cohort.train});
  const one = seal(cohort.support, sample.slice(0, 1), seed, membership, identity);
  const two = seal(cohort.support, sample, seed, membership, identity);
  const n = totalKnown(cohort.train);
  const extend = kind => ({forward: one[kind].F + (n - 1) * (two[kind].F - one[kind].F),
    gradient: one[kind].G + (n - 1) * (two[kind].G - one[kind].G)});
  const a = extend("a"), b = extend("b");
  const cap = 32 * (a.forward + a.gradient);
  assert([cap, ...Object.values(a), ...Object.values(b)].every(Number.isSafeInteger));
  return {a, b, cap, binding: digest({identity, seed, membership, a, b, cap})};
}

const weighted = Object.fromEntries(Object.entries(cohorts).map(([key, cohort]) => [key, {...cohort, support: budgetRows(cohort.support).rows}]));
const runtime = fileURLToPath(new URL("./m4_fit_torch.py", import.meta.url));
function child(stage, inputs, data, deadline = started + 300_000) {
  const remaining = deadline - performance.now();
  assert(remaining > 0);
  const run = spawnSync(process.env.PYTHON ?? "python3", [runtime, stage, device], {
    input: JSON.stringify({constants: C, shapes, cases: inputs, cohorts: data}), encoding: "utf8",
    timeout: Math.floor(remaining), maxBuffer: 16 * 1024 ** 2, env: {...process.env, PYTHONDONTWRITEBYTECODE: "1"},
  });
  if (run.error) throw run.error;
  assert.equal(run.status, 0, run.stderr);
  return JSON.parse(run.stdout);
}

const learned124 = unitPrior ? JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-124-forecasts.json", import.meta.url), "utf8")) : null;
if (unitPrior) {
  const priorByState = child("prior", [], {search: weighted.search}).search.map(p => quantize(p).map(n => Number(n) / 65536));
  assert(priorByState.every(p => p.every(v => v >= 0.0001)), "quantized unit prior floor");
  assert.deepEqual(learned124.states.map(i => priorByState[i]),
    learned124.forecasts.unit.map(p => quantize(p).map(n => Number(n) / 65536)), "unit control mass replay");
  cohorts.search.priorByState = weighted.search.priorByState = priorByState;
}

const cases = [];
const selectedCohorts = unitPrior ? {search: cohorts.search} : cohorts;
for (const [scope, cohort] of Object.entries(selectedCohorts)) {
  for (const seed of [11, 23, 47]) {
    const membership = structure(initialize(seed, "B"), cohort.support);
    const plan = budgetForCompleteQueries(cohort, seed, membership);
    if (scope === "sentinel") {
      const exact = seal(support, training.map(row => ({...row, p0: prior})), seed, membership, digest(training));
      assert.deepEqual([plan.a.forward, plan.a.gradient, plan.b.forward, plan.b.gradient, plan.cap],
        [exact.a.F, exact.a.G, exact.b.F, exact.b.G, exact.limits[0]]);
    }
    if (ablation && scope !== "sentinel") {
      for (const [arm, memoryMask] of Object.entries(arms)) cases.push({scope, seed, kind: "B", arm, memoryMask,
        params: initialize(seed, "B"), structure: membership, cap: plan.cap, cost: plan.b, planDigest: plan.binding});
    } else {
      for (const kind of ["A", "B"]) {
        const params = initialize(seed, kind);
        if (unitPrior) {
          assert.equal(shapes.at(-1)[0], "Wy");
          params.fill(0, -shapes.at(-1)[1]);
          assert.equal(plan.cap, learned124.work[`${kind}-${seed}`].cap);
        }
        const item = {scope, seed, kind, params, structure: kind === "B" ? membership : undefined,
          cap: plan.cap, cost: plan[kind.toLowerCase()], planDigest: plan.binding};
        cases.push(item);
        if (unitPrior && kind === "B" && seed === 23) cases.push({...item, arm: "episodic", memoryMask: [1, 0]});
      }
    }
  }
}

const fitted = child("fit", cases, weighted);
const sentinelChecks = [];
const learned = [];
const previous = ablation ? JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-091.json", import.meta.url), "utf8")) : null;
const replayChecks = [];
function verifyFit(measured, ref) {
  for (const key of ["cap", "spent", "steps", "forward", "gradient", "terminal"]) assert.equal(measured[key], ref[key]);
  const error = Math.max(...["initial", "trained"].map(key => Math.abs(measured[key] - ref[key])));
  assert(error <= 1e-8);
  return error;
}
for (const [i, item] of cases.entries()) {
  const result = fitted[i];
  if (item.scope === "sentinel") {
    const ref = archived.runs.find(run => run.seed === item.seed && run.kind === item.kind).training;
    sentinelChecks.push({seed: item.seed, kind: item.kind, error: verifyFit(result.training, ref)});
  } else {
    if (item.arm === "full") {
      const ref = previous.runs.find(row => row.scope === item.scope && row.kind === "B" && row.seed === item.seed);
      assert.equal(item.planDigest, ref.planDigest);
      replayChecks.push({scope: item.scope, seed: item.seed, error: verifyFit(result.training, ref.training)});
    }
    learned.push({...item, ...result, structure: item.kind === "B" ? structure(result.params, cohorts[item.scope].support) : undefined});
  }
}
const data = unitPrior ? {search: weighted.search} : {search: weighted.search, matched: weighted.matched};
const frozen = learned.filter(row => row.arm === "full").flatMap(row => Object.entries(arms)
  .filter(([name]) => name !== "full").map(([arm, memoryMask]) => ({...row, arm, memoryMask})));
const predictions = child("read", [...learned, ...frozen], data);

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

const runs = learned.map(({scope, seed, kind, arm, training: fit, planDigest, structure: slots}, i) => ({scope, seed, kind,
  ...(arm ? {arm} : {}),
  planDigest, training: fit, activeSlots: slots?.slots.length ?? 36, score: score(predictions.forecasts[i], data[scope])}));
const frozenRuns = frozen.map(({scope, seed, arm}, i) => ({scope, seed, arm,
  score: score(predictions.forecasts[learned.length + i], data[scope])}));
const labels = ablation ? Object.keys(arms) : ["A", "B"];
const comparisons = Object.fromEntries(Object.entries(data).map(([scope, cohort]) => {
  const median = label => runs.filter(row => row.scope === scope && (row.arm ?? row.kind) === label)
    .map(row => row.score.brier).sort((a, b) => a - b)[1];
  return [scope, {...Object.fromEntries(labels.map(label => [label, median(label)])), unit: score(predictions.unit[scope], cohort),
    support: cohort.support.length, observedSupport: cohort.support.filter(row => row.y !== null).length,
    trainCalls: totalCalls(cohort.train), observedTrain: totalKnown(cohort.train)}];
}));
assert(performance.now() - started <= 300_000);
const common = {fixtureDigest, device, heldFamily, sentinelChecks, comparisons, runs};
const report = ablation ? {run: "092", ...common, fresh, replayChecks, frozenRuns,
  keepRelation: Object.values(comparisons).every(c => c.episodic_only - c.full >= 0.01 && c.no_memory > c.full)} :
  {run: "091", ...common, keepB: Object.values(comparisons).every(({A, B, unit}) => B <= A + 0.02 && B <= unit.brier + 0.02)};
const comparable = value => JSON.parse(JSON.stringify(value, (_, field) => typeof field === "number" &&
  !Number.isInteger(field) ? Number(field.toFixed(9)) : field));
if (expectedReport) {
  assert.deepEqual(comparable(report), comparable(JSON.parse(readFileSync(expectedReport, "utf8"))));
} else if (!unitPrior) {
  console.log(JSON.stringify(report, null, 2));
}

if (forecastMode) {
  const states = Array.from({length: 512}, (_, i) => i).filter(i => families.final.includes(i >> 5));
  const final = p => states.map(i => p[i]);
  const forecasts = {}, work = {};
  for (const [i, row] of runs.entries()) if (row.scope === "search") {
    const id = `${row.kind}-${row.seed}${row.arm ? `-${row.arm}` : ""}`;
    forecasts[id] = final(predictions.forecasts[i]);
    const {cap, spent, steps, forward, gradient, terminal} = row.training;
    work[id] = {cap, spent, steps, forward, gradient, terminal, planDigest: row.planDigest};
  }
  forecasts.unit = final(predictions.unit.search);
  const totalGroups = new Set(support.map(row => row.g)).size;
  const knownGroups = new Set(support.filter(row => row.y !== null).map(row => row.g)).size;
  assert(states.length === 128 && Object.keys(work).length === (unitPrior ? 7 : 6) && new Set(searchGroups).size === size.search);
  const identity = {schema: "rtm/m4-learned-families/1", fixtureDigest, device, states, searchGroups,
    support: {totalGroups, knownGroups}, work, ...(unitPrior ? {variant: "unit-prior"} : {})};
  const probabilities = Object.values(forecasts).flat(2);
  assert(probabilities.every(Number.isFinite));
  let forecastErrors;
  if (bridgeExport || probeMode) {
    const original = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-125-forecasts.json", import.meta.url), "utf8"));
    assert.deepEqual(work, original.work, "125 training ledger");
    assert.deepEqual(searchGroups, original.searchGroups);
    assert.deepEqual(identity.support, original.support);
    forecastErrors = Object.fromEntries(Object.entries(forecasts).map(([id, matrix]) => [id,
      Math.max(...matrix.flatMap((row, i) => row.map((p, j) => Math.abs(p - original.forecasts[id][i][j]))))]));
    assert(Math.max(...Object.values(forecastErrors)) <= 1e-8, "125 standalone forecasts");
  }
  if (probeMode) {
    const stage = probeCounts ? "probe-counts" : "probe";
    const report = {run: probeCounts ? "141" : "140", fixtureDigest, work, forecastErrors,
      ...targetedProbe(support, learned, child, stage)};
    if (forecastMode.startsWith("--verify-")) {
      assert.deepEqual(comparable(report), comparable(JSON.parse(readFileSync(forecastFile, "utf8"))));
    } else {
      writeFileSync(forecastFile, JSON.stringify(report, null, 2) + "\n", {flag: "wx"});
    }
  } else if (bridgeExport) {
    const train = cohorts.search.train;
    const trainStates = train.flatMap((row, i) => row.slice(0, 5).some(Boolean) ? [i] : []);
    assert.equal(trainStates.length, 224);
    const index = support.findIndex(row => row.y !== null);
    assert(index >= 0);
    const revise = (revision, y) => support.map((row, i) => i === index
      ? {...row, revision: `${row.capture}-${revision}`, y} : row);
    const wrong = revise(2, (support[index].y + 1) % 5);
    const restored = revise(3, support[index].y);
    const views = {search: {...weighted.search, states: [...trainStates, ...states]},
      wrong: {...weighted.search, support: budgetRows(wrong).rows, states},
      restored: {...weighted.search, support: budgetRows(restored).rows, states}};
    const prefix = support.map((_, i) => support.slice(0, i + 1));
    const versioned = [...learned, ...["wrong", "restored"].flatMap(scope => learned.map(item => ({
      ...item, scope, structure: item.kind === "B"
        ? replay(item.params, scope === "wrong" ? [...prefix, wrong] : [...prefix, wrong, restored]).at(-1) : undefined,
    })))];
    const memory = child("memory", versioned, views);
    const vectors = Object.fromEntries(Object.keys(work).map((id, i) => [id, {
      fitAndFinal: memory[i], wrong: memory[i + learned.length], restored: memory[i + 2 * learned.length],
    }]));
    writeFileSync(forecastFile, JSON.stringify({...identity, schema: "rtm/m4-qwen-bridge-input/1",
      trainStates, trainCounts: trainStates.map(i => train[i].slice(0, 5)), forecastErrors,
      correction: {capture: support[index].capture, wrong: wrong[index].y, restored: restored[index].y},
      prior: views.search.states.map(i => predictions.unit.search[i]), vectors}) + "\n", {flag: "wx"});
  } else if (forecastMode === "--export-forecasts") {
    writeFileSync(forecastFile, JSON.stringify({...identity, forecasts}) + "\n", {flag: "wx"});
  } else {
    const {forecasts: saved, ...savedIdentity} = JSON.parse(readFileSync(forecastFile, "utf8"));
    assert.deepEqual(identity, savedIdentity);
    assert.deepEqual(Object.keys(forecasts), Object.keys(saved));
    for (const [id, matrix] of Object.entries(forecasts)) {
      assert.equal(matrix.length, saved[id].length);
      assert(matrix.every((row, i) => row.length === saved[id][i].length
        && row.every((p, j) => Math.abs(p - saved[id][i][j]) <= 1e-9)), "forecast replay tolerance");
    }
  }
}
