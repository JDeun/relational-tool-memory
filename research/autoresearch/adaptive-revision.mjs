import {gridWidth, sampleRecords, score, seeds} from "./audit-calibration.mjs";
import {testCells} from "./calibration-fixtures.mjs";
import {physicalOutcomes} from "./partial-dependence-model.mjs";
import {auditsPerRevision, current, paired, previous, revisionLogs} from "./revision-fixtures.mjs";
import {hypotheses, infer, nearby} from "./revision-inference.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const policies = [...hypotheses, "select", "adaptive"];
const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;

function evaluateCondition(phase, fixtures, calibration, auditLabels) {
  const heldout = testCells(fixtures, phase.settingRate, phase.localRate);
  const runs = seeds.map(seed => {
    const records = sampleRecords(seed, [previous, phase], calibration, auditLabels);
    const {oldLogs, newLogs} = revisionLogs(records.slice(0, previous.count), records.slice(previous.count));
    const {weights, selected, rates} = infer(oldLogs, newLogs);
    const scores = Object.fromEntries(policies.map((policy, i) => [policy, score(heldout, rates[i])]));
    return {weights, selected, scores};
  });
  const brier = Object.fromEntries(policies.map(policy => [policy, mean(runs.map(row => row.scores[policy]))]));
  const hypothesisWeights = Object.fromEntries(hypotheses.map((model, i) =>
    [model, mean(runs.map(row => row.weights[i]))]));
  const selectionFractions = Object.fromEntries(hypotheses.map((model, i) =>
    [model, runs.filter(row => row.selected === i).length / runs.length]));
  const bestFixed = Math.min(...hypotheses.map(policy => brier[policy]));
  return {scores: runs.map(row => row.scores),
    result: {phase, brier, hypothesisWeights, selectionFractions, regretToBestFixed: brier.adaptive - bestFixed}};
}

function evaluate({family, mask, readerCalls, cases, calibration, auditLabels}) {
  const physical = physicalOutcomes(cases);
  const all = [...current, ...nearby].map(phase => evaluateCondition(phase, physical, calibration, auditLabels));
  const main = all.slice(0, current.length);
  const conditions = all.map(row => row.result);
  const conditionAverages = seeds.map((_, i) => Object.fromEntries(policies.map(policy =>
    [policy, mean(main.map(row => row.scores[i][policy]))])));
  const aggregate = Object.fromEntries(policies.map(policy =>
    [policy, mean(conditionAverages.map(row => row[policy]))]));
  const comparisons = Object.fromEntries([...hypotheses, "select"].map(reference =>
    [reference, paired(conditionAverages, reference, "adaptive")]));
  const checks = {
    perCondition: main.every(({result}) => result.regretToBestFixed <= 0.002),
    acrossConditions: hypotheses.every(model => comparisons[model].gain >= 0.002 &&
      comparisons[model].gain > 2 * comparisons[model].standardError),
    versusSelection: comparisons.select.gain >= -0.001,
  };
  return {family, mask, readerCalls, conditions, aggregate, comparisons, checks,
    keep: Object.values(checks).every(Boolean)};
}

const report = {run: "067", previous, draws: seeds.length, auditsPerRevision, gridWidth, primaryConditions: current.length,
  families: workerFixtures("worker-audits").map(evaluate)};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
