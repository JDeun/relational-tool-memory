import assert from "node:assert/strict";
import {counts, grid, gridWidth, posteriorMean, sampleRecords, score, seeds, traceLog} from "./audit-calibration.mjs";
import {testCells} from "./calibration-fixtures.mjs";
import {physicalOutcomes} from "./partial-dependence-model.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const previous = {count: 96, settingRate: 1 / 8, localRate: 1 / 4};
const current = [
  {count: 32, settingRate: 1 / 8, localRate: 1 / 16},
  {count: 32, settingRate: 1 / 8, localRate: 3 / 8},
  {count: 32, settingRate: 1 / 8, localRate: 1 / 4},
  {count: 32, settingRate: 3 / 8, localRate: 1 / 16},
];
const auditsPerRevision = 16;
const policies = ["pooled", "currentOnly", "sharedSetting"];

function shareSetting(oldLogs, newLogs, width) {
  const bySetting = Array.from({length: width}, (_, i) => {
    const logs = oldLogs.slice(i * width, (i + 1) * width);
    const largest = Math.max(...logs);
    const sum = logs.reduce((total, log) => total + Math.exp(log - largest), 0);
    return largest + Math.log(sum / width);
  });
  return newLogs.map((log, i) => log + bySetting[Math.floor(i / width)]);
}

const hand = shareSetting([1, 3, 2, 8].map(Math.log), [2, 1, 5, 4].map(Math.log), 2);
[4, 2, 25, 20].forEach((mass, i) => assert(Math.abs(Math.exp(hand[i]) - mass) < 1e-12));
const noHistory = grid.map(() => 0);
assert.deepEqual(shareSetting(noHistory, grid.map(p => p.setting), gridWidth), grid.map(p => p.setting));

function fit(oldRecords, newRecords) {
  const oldCounts = counts(oldRecords, auditsPerRevision);
  const newCounts = counts(newRecords, auditsPerRevision);
  assert.equal(oldCounts.audits + newCounts.audits, 32);
  const oldLogs = grid.map(p => traceLog(oldCounts, p));
  const newLogs = grid.map(p => traceLog(newCounts, p));
  return {
    pooled: posteriorMean(oldLogs.map((log, i) => log + newLogs[i])),
    currentOnly: posteriorMean(newLogs),
    sharedSetting: posteriorMean(shareSetting(oldLogs, newLogs, gridWidth)),
  };
}

function paired(runs, baseline) {
  const deltas = runs.map(row => row[baseline] - row.sharedSetting);
  const gain = deltas.reduce((sum, delta) => sum + delta, 0) / deltas.length;
  const variance = deltas.reduce((sum, delta) => sum + (delta - gain) ** 2, 0) / (deltas.length - 1);
  return {gain, standardError: Math.sqrt(variance / deltas.length)};
}

function evaluate({family, mask, readerCalls, cases, calibration, auditLabels}) {
  const fixtures = physicalOutcomes(cases);
  const conditions = current.map(phase => {
    const heldout = testCells(fixtures, phase.settingRate, phase.localRate);
    const fixed = score(heldout, {setting: previous.settingRate, local: previous.localRate});
    const oracle = score(heldout, {setting: phase.settingRate, local: phase.localRate});
    const runs = seeds.map(seed => {
      const records = sampleRecords(seed, [previous, phase], calibration, auditLabels);
      assert.equal(records.length, previous.count + phase.count);
      const mean = fit(records.slice(0, previous.count), records.slice(previous.count));
      return {mean, scores: Object.fromEntries(policies.map(policy => [policy, score(heldout, mean[policy])]))};
    });
    const brier = Object.fromEntries(policies.map(policy => [policy,
      runs.reduce((sum, row) => sum + row.scores[policy], 0) / runs.length]));
    const meanRates = Object.fromEntries(policies.map(policy => [policy, Object.fromEntries(
      ["setting", "local"].map(rate => [rate, runs.reduce((sum, row) => sum + row.mean[policy][rate], 0) / runs.length]),
    )]));
    const scored = runs.map(row => row.scores);
    return {phase, fixed, oracle, brier, meanRates, versusCurrent: paired(scored, "currentOnly"),
      versusPooled: paired(scored, "pooled")};
  });
  const shifts = conditions.slice(0, 2);
  const passes = (comparison, threshold) =>
    comparison.gain >= threshold && comparison.gain > 2 * comparison.standardError;
  const keep = shifts.every(row => row.versusCurrent.gain >= -0.001) &&
    shifts.some(row => passes(row.versusCurrent, 0.001)) &&
    shifts.some(row => passes(row.versusPooled, 0.005));
  return {family, mask, readerCalls, conditions, keep};
}

const report = {run: "066", previous, draws: seeds.length, auditsPerRevision, gridWidth,
  families: workerFixtures("worker-audits").map(evaluate)};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
