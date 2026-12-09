import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {disagreementMass, testCells} from "./calibration-fixtures.mjs";
import {brier, calls, marginal, pattern, physicalOutcomes, shared} from "./partial-dependence-model.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const fixed = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-063.json", import.meta.url), "utf8"));
const settingRate = 1 / 8;
const fixedLocal = 1 / 4;
const budgets = [32, 128];
const sizes = [20, 40];
const stationaryRates = [1 / 16, fixedLocal, 3 / 8];
const separateCalls = calls - shared;

// When the first two votes disagree, the first has either sign with equal probability.
function tripletProbabilities(setting, local) {
  const differentSettings = marginal(setting, marginal(setting, local));
  const disagreement = 2 * local * (1 - local);
  const crossDisagreement = (1 - local) ** 2 * differentSettings + local ** 2 * (1 - differentSettings);
  return [disagreement, crossDisagreement, 1 - disagreement - crossDisagreement];
}

function oneLikelihood({group, separate}, setting, local) {
  const same = pattern(shared - group, shared, local);
  const inverted = pattern(group, shared, local);
  return ((1 - setting) * same + setting * inverted) *
    pattern(separateCalls - separate, separateCalls, marginal(setting, local));
}

function grid(size, cells) {
  const midpoints = Array.from({length: size}, (_, i) => (i + 0.5) / (2 * size));
  return midpoints.flatMap(setting => midpoints.map(local => ({
    setting, local, log: tripletProbabilities(setting, local).map(Math.log),
    one: cells.map(cell => oneLikelihood(cell, setting, local)),
  })));
}

function normalizePair(one) {
  return one.map((mass, index) => mass / (mass + one[one.length - 1 - index]));
}

function predict(points, cells, disagree, cross, agree) {
  const logs = points.map(({log}) => disagree * log[0] + cross * log[1] + agree * log[2]);
  const maxLog = Math.max(...logs);
  const one = new Float64Array(cells.length);
  let total = 0, settingMean = 0, localMean = 0;
  for (const [i, point] of points.entries()) {
    const weight = Math.exp(logs[i] - maxLog);
    total += weight;
    settingMean += weight * point.setting;
    localMean += weight * point.local;
    for (let j = 0; j < one.length; j++) one[j] += weight * point.one[j];
  }
  const average = cells.map(cell => oneLikelihood(cell, settingMean / total, localMean / total));
  // The mass for outcome 0 is the mass for outcome 1 after complementing every vote.
  return {predictive: normalizePair(one), meanRates: normalizePair(average)};
}

function score(probs, cells) {
  return cells.reduce((sum, {outcomeMass: [zero, one]}, i) =>
    sum + zero * brier(probs[i], 0) + one * brier(probs[i], 1), 0);
}

function audit(calibration, local) {
  const mass = disagreementMass(calibration, settingRate, local);
  assert(Math.abs(mass[2] - mass[3]) < 1e-12);
  const collapsed = [mass[2] + mass[3], mass[1], mass[0]];
  const theoretical = tripletProbabilities(settingRate, local);
  collapsed.forEach((value, i) => assert(Math.abs(value - theoretical[i]) < 1e-12));
  return collapsed;
}

function evaluateGrid(points, cells, scenarios, budget) {
  const logs = scenarios.map(({calibrationMass}) => calibrationMass.map(Math.log));
  const logFactorials = [0];
  for (let n = 1; n <= budget; n++) logFactorials[n] = logFactorials[n - 1] + Math.log(n);
  const results = scenarios.map(() => ({mass: 0, predictive: 0, meanRates: 0, outcomes: []}));
  for (let a = 0; a <= budget; a++) {
    for (let b = 0; b <= budget - a; b++) {
      const c = budget - a - b;
      const coefficient = logFactorials[budget] - logFactorials[a] - logFactorials[b] - logFactorials[c];
      const predictions = predict(points, cells, a, b, c);
      for (const [index, {heldout}] of scenarios.entries()) {
        const log = logs[index];
        const mass = Math.exp(coefficient + a * log[0] + b * log[1] + c * log[2]);
        const row = results[index];
        const predictive = score(predictions.predictive, heldout);
        row.mass += mass;
        row.predictive += mass * predictive;
        row.meanRates += mass * score(predictions.meanRates, heldout);
        row.outcomes.push({mass, predictive});
      }
    }
  }
  return results.map(({mass, predictive, meanRates, outcomes}) => {
    assert(Math.abs(mass - 1) < 1e-11);
    let cumulative = 0;
    const tail = outcomes.sort((a, b) => a.predictive - b.predictive)
      .find(row => (cumulative += row.mass) >= 0.9).predictive;
    return {predictive, meanRates, predictiveP90: tail};
  });
}

function evaluate({family, mask, readerCalls, cases, calibration}) {
  const physical = physicalOutcomes(cases);
  const scenarios = [...stationaryRates.map(local => [local, local]), [fixedLocal, stationaryRates[0]]]
    .map(([calibrationLocal, local]) => ({
      calibrationLocal, local, heldout: testCells(physical, settingRate, local),
      calibrationMass: audit(calibration, calibrationLocal),
    }));
  const cells = scenarios[0].heldout;
  for (const [i, cell] of cells.entries()) {
    const other = cells[cells.length - 1 - i];
    assert.equal(cell.group + other.group, shared);
    assert.equal(cell.separate + other.separate, separateCalls);
  }
  const single = grid(1, cells);
  const singlePrediction = predict(single, cells, 7, 9, 16);
  singlePrediction.predictive.forEach((p, i) => assert(Math.abs(p - singlePrediction.meanRates[i]) < 1e-12));
  const primary = grid(sizes[0], cells);
  const prior = predict(primary, cells, 0, 0, 0).predictive;
  const runs = budgets.map(budget => evaluateGrid(primary, cells, scenarios, budget));
  const refined = evaluateGrid(grid(sizes[1], cells), cells, scenarios, budgets.at(-1));
  const priorReport = fixed.families.find(row => row.family === family);
  const conditions = scenarios.map(({calibrationLocal, local, heldout}, i) => {
    const control = priorReport.conditions.find(row => row.local === local);
    const stale = calibrationLocal !== local;
    const oldFit = stale ? priorReport.staleCalibrationAt128 : control.calibrated[128];
    return {calibrationLocal, local, fixedGroup: control.fixed.full, momentGroup128: oldFit.brier.full,
      momentMajority128: oldFit.brier.majority, oracle: control.oracle, priorOnly: score(prior, heldout),
      calibrated: Object.fromEntries(budgets.map((budget, n) => [budget, runs[n][i]])),
      refined128: refined[i].predictive};
  });
  const [low, middle, high] = conditions;
  const stationary = [low, middle, high];
  const improvementOverMean = stationary.map(row => row.calibrated[128].meanRates - row.calibrated[128].predictive);
  const checks = {
    lowNoise: low.fixedGroup - low.calibrated[128].predictive >= 0.003 &&
      low.calibrated[128].predictive <= low.momentMajority128 + 0.001,
    otherNoise: [middle, high].every(row => row.calibrated[128].predictive <= row.fixedGroup + 0.005),
    posteriorIntegration: improvementOverMean.every(gain => gain >= -0.001) &&
      improvementOverMean.some(gain => gain >= 0.0001),
    gridResolution: stationary.every(row => Math.abs(row.calibrated[128].predictive - row.refined128) <= 0.002),
  };
  return {family, mask, readerCalls, conditions, checks, keep: Object.values(checks).every(Boolean)};
}

const report = {run: "064", budgets, gridWidths: sizes, families: workerFixtures(true).map(evaluate)};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
