import assert from "node:assert/strict";
import {allBits, brier, calls, distribution, groupRatio, likelihoodRatio, majorityRate, marginal,
  ones, pattern, physicalOutcomes, probability, shared, sharedBits} from "./partial-dependence-model.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const settingRate = 1 / 8;
const fixedLocal = 1 / 4;
const localRates = [1 / 16, fixedLocal, 3 / 8];
const budgets = [32, 128];
const policies = ["independent", "majority", "full"];
const independentCalls = calls - shared;

function disagreementMass(calibration, q) {
  const mass = [0, 0, 0, 0];
  for (const jobs of calibration) {
    assert.equal(jobs.length, 3);
    for (const {normal, drifted} of jobs) {
      assert.equal(normal, jobs[0].normal);
      assert.equal(drifted, normal ^ 1);
    }
    for (let settings = 0; settings < 4; settings++) {
      for (let local = 0; local < 8; local++) {
        const votes = jobs.map(({normal, drifted}, i) => {
          const settingError = (settings >> (i === 2 ? 1 : 0)) & 1;
          return (settingError ^ ((local >> i) & 1)) ? drifted : normal;
        });
        const cell = 2 * (votes[0] ^ votes[1]) + (votes[0] ^ votes[2]);
        mass[cell] += pattern(ones[settings], 2, settingRate) * pattern(ones[local], 3, q) / calibration.length;
      }
    }
  }
  const near = (a, b) => assert(Math.abs(a - b) < 1e-12);
  near(mass.reduce((sum, value) => sum + value, 0), 1);
  near(mass[2] + mass[3], 2 * q * (1 - q));
  const m = marginal(settingRate, q);
  near(mass[1] + mass[3], 2 * m * (1 - m));
  return mass;
}

function counts(mass, budget) {
  const width = budget + 1;
  let current = new Float64Array(width ** 2);
  let next = new Float64Array(current.length);
  current[0] = 1;
  for (let n = 0; n < budget; n++) {
    next.fill(0);
    for (let same = 0; same <= n; same++) {
      for (let different = 0; different <= n; different++) {
        const index = same * width + different;
        const weight = current[index];
        next[index] += weight * mass[0];
        next[index + 1] += weight * mass[1];
        next[index + width] += weight * mass[2];
        next[index + width + 1] += weight * mass[3];
      }
    }
    [current, next] = [next, current];
  }
  assert(Math.abs(current.reduce((sum, prob) => sum + prob, 0) - 1) < 1e-12);
  return current;
}

function fit(same, different, budget) {
  const inverse = count => {
    const d = (count + 0.5) / (budget + 1);
    return Math.min(0.49, (1 - Math.sqrt(Math.max(0, 1 - 2 * d))) / 2);
  };
  const local = inverse(same);
  const combined = Math.max(local, inverse(different));
  const setting = Math.min(0.49, (combined - local) / (1 - 2 * local));
  return {setting, local};
}

function testCells(physical, local) {
  const masses = physical.map(row => distribution(row, settingRate, local).observed);
  const cells = Array.from({length: shared + 1}, (_, group) =>
    Array.from({length: independentCalls + 1}, (_, separate) => ({group, separate, outcomeMass: [0, 0]})));
  for (let bits = 0; bits <= allBits; bits++) {
    const group = ones[bits & sharedBits];
    const cell = cells[group][ones[bits] - group];
    for (const [y, values] of masses.entries()) cell.outcomeMass[y] += values[bits] / 2;
  }
  return cells.flat();
}

function score(cells, {setting, local}) {
  const error = marginal(setting, local);
  const majority = majorityRate(setting, local);
  const scores = {independent: 0, majority: 0, full: 0};
  for (const {group, separate, outcomeMass: [zero, one]} of cells) {
    const odds = likelihoodRatio(separate, independentCalls, error);
    const sign = Math.sign(group - shared / 2);
    const predictions = {
      independent: probability(likelihoodRatio(group + separate, calls, error)),
      majority: probability(odds * likelihoodRatio((sign + 1) / 2, 1, majority)),
      full: probability(odds * groupRatio(group, setting, local)),
    };
    for (const policy of policies) scores[policy] += zero * brier(predictions[policy], 0) + one * brier(predictions[policy], 1);
  }
  return scores;
}

function evaluateCalibration(cells, mass, budget) {
  const width = budget + 1;
  const means = {independent: 0, majority: 0, full: 0};
  const estimatedMean = {setting: 0, local: 0};
  const outcomes = [];
  for (const [index, weight] of counts(mass, budget).entries()) {
    if (!weight) continue;
    const estimates = fit(Math.floor(index / width), index % width, budget);
    const scores = score(cells, estimates);
    for (const policy of policies) means[policy] += weight * scores[policy];
    estimatedMean.setting += weight * estimates.setting;
    estimatedMean.local += weight * estimates.local;
    outcomes.push({score: scores.full, weight});
  }
  let cumulative = 0;
  const quantile = outcomes.sort((a, b) => a.score - b.score).find(({weight}) => (cumulative += weight) >= 0.9).score;
  return {estimatedMean, brier: means, fullBrierP90: quantile};
}

function evaluate({family, mask, readerCalls, cases, calibration}) {
  const physical = physicalOutcomes(cases);
  const conditions = localRates.map(local => {
    const cells = testCells(physical, local);
    const mass = disagreementMass(calibration, local);
    const fixed = score(cells, {setting: settingRate, local: fixedLocal});
    const oracle = score(cells, {setting: settingRate, local}).full;
    const optimal = cells.reduce((sum, {outcomeMass: [zero, one]}) => sum + 2 * zero * one / (zero + one), 0);
    assert(Math.abs(oracle - optimal) < 1e-12);
    const calibrated = Object.fromEntries(budgets.map(n => [n, evaluateCalibration(cells, mass, n)]));
    return {local, fixed, oracle, calibrated};
  });
  const [low, ...others] = conditions;
  const fitLow = low.calibrated[128].brier;
  const stale = evaluateCalibration(testCells(physical, low.local), disagreementMass(calibration, fixedLocal), 128);
  const keep = low.fixed.full - fitLow.full >= 0.003 &&
    fitLow.full <= Math.min(low.fixed.majority, fitLow.majority) + 0.001 &&
    others.every(row => row.calibrated[128].brier.full <= row.fixed.full + 0.005);
  return {family, mask, readerCalls, evaluationCases: cases.length, calibrationFixtures: calibration.length,
    conditions, staleCalibrationAt128: stale, keep};
}

console.log(JSON.stringify({run: "063", settingRate, fixedLocal, budgets, families: workerFixtures(true).map(evaluate)},
  (_, value) => typeof value === "number" ? Number(value.toPrecision(12)) : value, 2));
