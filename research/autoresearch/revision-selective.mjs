import assert from "node:assert/strict";
import {probabilities, sampleRecords, seeds} from "./audit-calibration.mjs";
import {testCells} from "./calibration-fixtures.mjs";
import {physicalOutcomes} from "./partial-dependence-model.mjs";
import {auditsPerRevision, current, previous, revisionLogs} from "./revision-fixtures.mjs";
import {infer, nearby} from "./revision-inference.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const riskGoal = 0.1;
const coverageGoal = 0.25;
const strictThreshold = 0.075;
const policies = ["currentOnly", "currentStrict", "adaptive", "agreement"];
const action = (low, high, limit = riskGoal) => high <= limit ? 0 : low >= 1 - limit ? 1 : null;
assert.equal(action(0.15, 0.95), null);
assert.equal(action(0.02, 0.08), 0);
assert.equal(action(0.92, 0.95), 1);

const empty = () => ({mass: 0, wrong: 0, excessRiskMass: 0, worst: 0,
  direction: [{mass: 0, wrong: 0}, {mass: 0, wrong: 0}]});

function add(tally, outcomeMass, chosen) {
  if (chosen === null) return;
  const mass = outcomeMass[0] + outcomeMass[1];
  const wrong = outcomeMass[1 - chosen];
  const conditional = wrong / mass;
  tally.mass += mass;
  tally.wrong += wrong;
  if (conditional > riskGoal + 1e-12) tally.excessRiskMass += mass;
  tally.worst = Math.max(tally.worst, conditional);
  tally.direction[chosen].mass += mass;
  tally.direction[chosen].wrong += wrong;
}

function summarize(tally, draws) {
  const ratio = (wrong, mass) => mass > 0 ? wrong / mass : null;
  const direction = tally.direction.map(({mass, wrong}) => ({coverage: mass / draws, risk: ratio(wrong, mass)}));
  return {coverage: tally.mass / draws, risk: ratio(tally.wrong, tally.mass),
    excessConditionalRiskFraction: ratio(tally.excessRiskMass, tally.mass),
    worstConditionalRisk: tally.mass ? tally.worst : null, proceed: direction[0], skip: direction[1]};
}

function oracle(cells) {
  const exact = empty();
  const entries = cells.map(({outcomeMass: [zero, one]}) => {
    const mass = zero + one;
    const p = one / mass;
    add(exact, [zero, one], action(p, p));
    return {mass, risk: Math.min(zero, one) / mass};
  });
  let coverage = 0, wrong = 0;
  for (const {mass, risk} of entries.sort((a, b) => a.risk - b.risk)) {
    const affordable = risk <= riskGoal ? mass :
      Math.min(mass, Math.max(0, riskGoal * coverage - wrong) / (risk - riskGoal));
    coverage += affordable;
    wrong += affordable * risk;
  }
  const threshold = summarize(exact, 1);
  assert(coverage + 1e-12 >= threshold.coverage && coverage <= 1 + 1e-12);
  assert(wrong <= coverage * riskGoal + 1e-12);
  return {threshold, maxCoverageAtRisk: coverage};
}

function evaluatePhase(phase, fixtures, calibration, auditLabels) {
  const cells = testCells(fixtures, phase.settingRate, phase.localRate);
  const tallies = Object.fromEntries(policies.map(name => [name, empty()]));
  for (const seed of seeds) {
    const records = sampleRecords(seed, [previous, phase], calibration, auditLabels);
    const {oldLogs, newLogs} = revisionLogs(records.slice(0, previous.count), records.slice(previous.count));
    const {rates} = infer(oldLogs, newLogs);
    const [pooled, shared, currentOnly, , adaptive] = rates.map(row => probabilities(cells, row));
    for (const [i, {outcomeMass}] of cells.entries()) {
      const low = Math.min(pooled[i], shared[i], currentOnly[i]);
      const high = Math.max(pooled[i], shared[i], currentOnly[i]);
      const chosen = action(low, high);
      const currentAction = action(currentOnly[i], currentOnly[i]);
      if (chosen !== null) assert.equal(chosen, currentAction);
      add(tallies.currentOnly, outcomeMass, currentAction);
      add(tallies.currentStrict, outcomeMass, action(currentOnly[i], currentOnly[i], strictThreshold));
      add(tallies.adaptive, outcomeMass, action(adaptive[i], adaptive[i]));
      add(tallies.agreement, outcomeMass, chosen);
    }
  }
  const reference = oracle(cells);
  const results = Object.fromEntries(policies.map(name => [name, summarize(tallies[name], seeds.length)]));
  for (const policy of Object.values(results)) {
    if (policy.risk !== null && policy.risk <= riskGoal) assert(policy.coverage <= reference.maxCoverageAtRisk + 1e-10);
  }
  const directCoverage = reference.threshold.coverage;
  const requiredCoverage = directCoverage >= coverageGoal ? coverageGoal : 0.8 * directCoverage;
  return {phase, reference, requiredCoverage, results,
    agreementCoverageLoss: results.currentOnly.coverage - results.agreement.coverage,
    riskPass: results.agreement.risk !== null && results.agreement.risk <= riskGoal,
    coveragePass: results.agreement.coverage >= requiredCoverage};
}

function evaluate({family, mask, readerCalls, cases, calibration, auditLabels}) {
  const physical = physicalOutcomes(cases);
  const conditions = [...current, ...nearby].map(phase => evaluatePhase(phase, physical, calibration, auditLabels));
  const keep = conditions.slice(0, current.length).every(row => row.riskPass && row.coveragePass);
  return {family, mask, readerCalls, conditions, keep};
}

const report = {run: "068", previous, draws: seeds.length, auditsPerRevision, riskGoal, coverageGoal, strictThreshold,
  primaryConditions: current.length, families: workerFixtures("worker-audits").map(evaluate)};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
