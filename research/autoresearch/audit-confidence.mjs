import assert from "node:assert/strict";
import {allBits, calls, marginal, pattern, physicalOutcomes} from "./partial-dependence-model.mjs";
import {current} from "./revision-fixtures.mjs";
import {allocate, maximumCoverage} from "./selective-risk.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const alpha = 0.05;
const riskGoal = 0.1;
const coverageGoal = 0.25;
const budgets = Array.from({length: 12}, (_, i) => 32 * 2 ** i);
const phases = [current[1], current[3]];

function binomialCoefficients(n) {
  const logs = new Float64Array(n + 1);
  for (let k = 1; k <= Math.floor(n / 2); k++) {
    logs[k] = logs[k - 1] + Math.log(n - k + 1) - Math.log(k);
    logs[n - k] = logs[k];
  }
  return logs;
}

function logCDF(k, n, rate, coefficient) {
  let total = 1, term = 1;
  for (let j = k; j > 0; j--) {
    const ratio = (j / (n - j + 1)) * ((1 - rate) / rate);
    term *= ratio;
    total += term;
    // Following ratios are smaller, so this bounds the uncomputed geometric tail.
    if (term * ratio <= 1e-15 * total * (1 - ratio)) break;
  }
  return coefficient + k * Math.log(rate) + (n - k) * Math.log1p(-rate) + Math.log(total);
}

function upperRate(k, n, coefficient) {
  let low = k / n, high = 0.5;
  const cutoff = Math.log(alpha);
  if (low >= high || logCDF(k, n, high, coefficient) >= cutoff) return high;
  for (let i = 0; i < 42; i++) {
    const mid = (low + high) / 2;
    if (logCDF(k, n, mid, coefficient) > cutoff) low = mid;
    else high = mid;
  }
  return high;
}

assert(Math.abs(upperRate(0, 32, 0) - (1 - alpha ** (1 / 32))) < 1e-12);

const testCoefficients = binomialCoefficients(calls);
function pairedPatterns(rate) {
  return Array.from({length: (calls + 1) / 2}, (_, errors) => {
    const correct = pattern(errors, calls, rate), wrong = pattern(calls - errors, calls, rate);
    const multiplicity = Math.round(Math.exp(testCoefficients[errors]));
    return {mass: multiplicity * (correct + wrong), wrong: multiplicity * wrong, risk: wrong / (correct + wrong)};
  });
}

function riskAt(truth, estimatedRate) {
  const fractions = allocate(pairedPatterns(estimatedRate), riskGoal);
  let coverage = 0, wrong = 0;
  for (const [i, fraction] of fractions.entries()) {
    coverage += fraction * truth[i].mass;
    wrong += fraction * truth[i].wrong;
  }
  return {coverage, wrong};
}

function evaluateBudget(n, coefficients, phase, upperCache) {
  const actualRate = marginal(phase.settingRate, phase.localRate);
  const truth = pairedPatterns(actualRate);
  const names = ["point", "upper"];
  const totals = Object.fromEntries(names.map(name => [name, {coverage: 0, wrong: 0, exceedance: 0}]));
  let auditedMass = 0, boundMisses = 0;
  for (let k = 0; k <= n; k++) {
    const weight = Math.exp(coefficients[k] + k * Math.log(actualRate) + (n - k) * Math.log1p(-actualRate));
    if (weight < 1e-17) continue;
    auditedMass += weight;
    if (!upperCache.has(k)) upperCache.set(k, upperRate(k, n, coefficients[k]));
    const upper = upperCache.get(k);
    if (upper < actualRate) boundMisses += weight;
    const rates = {point: Math.min(0.5, (k + 0.5) / (n + 1)), upper};
    for (const name of names) {
      const {coverage, wrong} = riskAt(truth, rates[name]);
      totals[name].coverage += weight * coverage;
      totals[name].wrong += weight * wrong;
      if (wrong > riskGoal * coverage + 1e-12) {
        totals[name].exceedance += weight;
        if (name === "upper") assert(upper < actualRate);
      }
    }
  }
  assert(Math.abs(auditedMass - 1) < 1e-8);
  assert(boundMisses / auditedMass <= alpha + 1e-10);
  const policies = Object.fromEntries(names.map(name => {
    const {coverage, wrong, exceedance} = totals[name];
    return [name, {coverage: coverage / auditedMass, risk: coverage ? wrong / coverage : null,
      riskExceedance: exceedance / auditedMass}];
  }));
  const {coverage, risk, riskExceedance} = policies.upper;
  return {n, ...policies, boundMisses: boundMisses / auditedMass,
    pass: coverage >= coverageGoal && risk !== null && risk <= riskGoal && riskExceedance <= alpha};
}

const rows = budgets.map(n => {
  const coefficients = binomialCoefficients(n);
  const cache = new Map();
  return phases.map(phase => evaluateBudget(n, coefficients, phase, cache));
});
const conditions = phases.map((phase, i) => {
  const actualRate = marginal(phase.settingRate, phase.localRate);
  const levels = rows.map(row => row[i]);
  return {phase, actualRate, oracleCoverage: maximumCoverage(pairedPatterns(actualRate), riskGoal).coverage,
    levels, firstPassingAuditCount: levels.find(row => row.pass)?.n ?? null};
});
const families = workerFixtures("worker-audits").map(({family, mask, readerCalls, cases, calibration, auditLabels}) => {
  assert.deepEqual(physicalOutcomes(cases), [{normal: 0, drifted: allBits}, {normal: allBits, drifted: 0}]);
  for (const [i, support] of calibration.entries()) for (const j of [0, 2]) {
    assert.equal(support[j].normal, auditLabels[i]);
    assert.equal(support[j].drifted, auditLabels[i] ^ 1);
  }
  return {family, mask, readerCalls};
});

const report = {run: "071", supportCalls: calls, alpha, riskGoal, coverageGoal, budgets, families, conditions,
  keepAtCurrentBudget: conditions.every(row => row.levels[0].pass)};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
