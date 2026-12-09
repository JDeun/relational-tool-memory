import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {initialize, sealWorkBudget} from "./freeze-budget-v1.mjs";
import {budgetPlan, countTape, evaluate, layout, objective, work, WorkBudget} from "./math-comparators-v0.2.mjs";
import {evolve, observations, relationGraph, synthetic} from "./math-parallel-pilot-v0.8.mjs";

const digest = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
const features = (a, b) => [2 + a, 2 + b, ...Array(7).fill(2)];
const status = bit => bit ? 4 : 0;
const query = {x: features(1, 0), p0: [.485, .01, .01, .01, .485]};
const seedList = [11, 23, 47];
const settings = process.argv[2] ?? "8";
assert(["8", "64", "b-steps", "b-active", "correction"].includes(settings),
  "usage: memory-fit-pilot-v1.mjs [8|64|b-steps|b-active|correction]");
const updateDiagnostic = settings === "b-steps";
const correctionDiagnostic = settings === "correction";
const activeOnly = settings === "b-active" || correctionDiagnostic;
const budgetMultiplier = activeOnly ? 64 : Number(settings);
function caseFrom(id, evidence, y) {
  return {
    query: {...query, g: id, y: y === null ? null : status(y)},
    rows: evidence.map((bit, i) => ({...synthetic(`${id}/${i}`, 0, {y: status(bit)}), x: features(0, i)})),
  };
}
const training = Array.from({length: 24}, (_, i) => {
  const draw = Buffer.from(digest(["rtm-pilot-023", "train", i]), "hex");
  const mode = draw[0] & 1;
  const y = parity => parity ^ mode;
  const first = y(0) ^ Number(draw[1] < 16), second = y(1) ^ Number(draw[2] < 16);
  const outcome = y(1) ^ Number(draw[3] < 16);
  return caseFrom(`train-${i}`, [first, second], outcome);
});
const law = [[0, 0], [0, 1], [1, 0], [1, 1]].map(([a, b], index) => ({
  ...caseFrom(`population-${index}`, [a, b], null),
  mass: a === b ? 15 / 256 : 113 / 256,
  positive: a === b ? .5 : a === 0 ? 211 / 226 : 15 / 226,
}));
assert.equal(law.reduce((s, x) => s + x.mass, 0), 1);
const asQuery = ({query, rows}) => ({...query, support: rows.map(({x, y, g}) => ({x, y, g}))});
const sourceBatch = training.map(asQuery);
const models = {A: layout("ER", 64), "E-only": layout("E", 64), "E+pooling": layout("EG4", 64)};
assert.equal(models.A.N, models["E+pooling"].N);

function brier(forecast, positive) {
  const norm = forecast.reduce((sum, p) => sum + p * p, 0);
  return 1 + norm - 2 * ((1 - positive) * forecast[0] + positive * forecast[4]);
}
const mean = (fn) => law.reduce((sum, state, i) => sum + state.mass * fn(state, i), 0);
const oracle = mean(state => brier([1 - state.positive, 0, 0, 0, state.positive], state.positive));
assert(Math.abs(oracle - 1215 / 7232) < 1e-15);

function correctionMetrics(predict, cleanForecasts) {
  const observations = [0, 1].map(observation => {
    let before = 0, after = 0, improved = 0, worsened = 0, tied = 0;
    for (const [i, state] of law.entries()) {
      const dirty = {...state, rows: state.rows.map((row, j) => j === observation
        ? {...row, y: status(Number(row.y !== status(1)))} : row)};
      const original = brier(predict(dirty, i), state.positive);
      const restored = predict(state, i);
      assert.deepEqual(restored, cleanForecasts[i], "repair agrees with clean view");
      const repaired = brier(restored, state.positive);
      before += state.mass * original;
      after += state.mass * repaired;
      if (original - repaired > 1e-12) improved += state.mass;
      else if (repaired - original > 1e-12) worsened += state.mass;
      else tied += state.mass;
    }
    return {observation, corruptBrier: before, repairedBrier: after, recovery: before - after,
      improvedMass: improved, worsenedMass: worsened, tiedMass: tied};
  });
  const average = key => (observations[0][key] + observations[1][key]) / 2;
  return {corruptBrier: average("corruptBrier"), repairedBrier: average("repairedBrier"),
    recovery: average("recovery"), improvedMass: average("improvedMass"),
    worsenedMass: average("worsenedMass"), tiedMass: average("tiedMass"), observations};
}

function fittedCount(bucket) {
  const counts = new Map();
  for (const state of training) {
    const key = bucket(state.rows);
    const group = counts.get(key) ?? {n: 0, yes: 0};
    group.n++;
    group.yes += Number(state.query.y === status(1));
    counts.set(key, group);
  }
  const forecast = state => {
    const group = counts.get(bucket(state.rows)) ?? {n: 0, yes: 0};
    const p = (group.yes + 1) / (group.n + 2);
    return [.97 * (1 - p), .01, .01, .01, .97 * p];
  };
  const forecasts = law.map(forecast);
  return {matchedBrier: mean((state, i) => brier(forecasts[i], state.positive)),
    independentMemoryBrier: mean(state => mean((_, j) => brier(forecasts[j], state.positive))),
    positiveForecastByHistory: forecasts.map(p => p[4]),
    ...(correctionDiagnostic ? {correction: correctionMetrics(forecast, forecasts)} : {})};
}

const result = [];
const comparisons = correctionDiagnostic ? ["B", "E+pooling"]
  : updateDiagnostic || activeOnly ? ["B"] : ["A", "B", "E-only", "E+pooling"];
for (const seed of seedList) {
  const anchor = initialize(seed, "B");
  const bind = item => ({...item, structure: evolve({next: 1, slots: []}, observations(anchor, item.rows).z)});
  const fixedBatch = training.map(bind);
  const sealed = sealWorkBudget(digest(training), sourceBatch, fixedBatch, seed, {activeOnly});
  const fixedLaw = law.map(bind);
  for (const model of comparisons) {
    const isB = model === "B";
    const arch = models[model];
    const pair = model === "A" || isB;
    const cost = pair ? (isB ? sealed.b : sealed.a) : budgetPlan(arch, sourceBatch);
    const cap = updateDiagnostic ? 128 * (cost.G + 41 * cost.F) : budgetMultiplier * (sealed.a.F + sealed.a.G);
    const meter = new WorkBudget(cap, cost);
    let params = isB ? anchor : initialize(seed, "A").slice(0, arch.N);
    const objectiveAt = (weights, grad) => pair ? sealed.evaluate(model, weights, grad)
      : objective(arch, weights, sourceBatch, {grad});
    const before = objectiveAt(params, false).loss;
    let steps = 0, terminal;
    while (true) {
      const step = meter.step(params, objectiveAt);
      terminal = step.status;
      if (!step.accepted) break;
      params = step.params;
      steps++;
    }
    assert(meter.used <= cap && steps > 0);
    const after = objectiveAt(params, false).loss;
    assert(after < before, "fitting decreases the objective");
    const forward = (state, i, tape) => isB
      ? relationGraph(params, state.query, state.rows, fixedLaw[i].structure, false, tape, {activeOnly})
      : evaluate(arch, params, asQuery(state), {grad: false});
    const forecasts = law.map((state, i) => forward(state, i).p);
    let correction;
    if (correctionDiagnostic) {
      let forwardWork = 0, calls = 0;
      const predict = (state, i) => {
        const tape = isB ? countTape(false) : undefined;
        const ran = forward(state, i, tape);
        forwardWork += work(isB ? tape.cost : ran.cost);
        calls++;
        return ran.p;
      };
      correction = correctionMetrics(predict, forecasts);
      assert.equal(calls, 2 * law.length * correction.observations.length);
      correction.workPerRead = forwardWork / calls;
    }
    result.push({seed, model, parameters: params.length, cap, spent: meter.used, steps,
      forwardEvaluations: meter.forward, gradientEvaluations: meter.gradient, terminal, before, after,
      matchedBrier: mean((state, i) => brier(forecasts[i], state.positive)),
      independentMemoryBrier: mean(state => mean((_, j) => brier(forecasts[j], state.positive))),
      ...(activeOnly ? {plan: {forward: cost.F, gradient: cost.G}} : {}),
      ...(correctionDiagnostic ? {correction} : {}),
    });
  }
}
const report = {node: process.version, arch: process.arch, device: "cpu", trainingEnvironments: training.length,
  trainingDigest: digest(training), priorBrier: mean(state => brier(query.p0, state.positive)),
  pairOracleBrier: oracle, runs: result};
if (budgetMultiplier === 64) {
  report.budgetMultiplier = budgetMultiplier;
  report.fittedCounts = {
    intercept: fittedCount(() => "all"),
    outcomeCount: fittedCount(rows => rows.filter(row => row.y === status(1)).length),
    orderedPairs: fittedCount(rows => rows.map(row => row.y).join(",")),
  };
}
if (updateDiagnostic) report.maximumGradientCalls = 128;
if (activeOnly) report.activeOnly = true;
if (correctionDiagnostic) {
  report.diagnostic = "correction";
  const table = report.fittedCounts.orderedPairs.correction;
  table.correctedKeys = law.length * table.observations.length;
  table.lookups = 2 * table.correctedKeys;
}
console.log(JSON.stringify(report, null, 2));
