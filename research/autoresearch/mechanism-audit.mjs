import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {testCells} from "./calibration-fixtures.mjs";
import {counts, grid, gridWidth, posteriorMean, productLog, sampleRecords, score, seeds, traceLog} from "./audit-calibration.mjs";
import {marginal, ones, pattern, physicalOutcomes} from "./partial-dependence-model.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const previous = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-064.json", import.meta.url), "utf8"));
const settingRate = 1 / 8;
const localRates = [1 / 16, 1 / 4, 3 / 8];
const auditBudgets = [8, 32];
const triples = 128;
const policies = ["unlabeled", "labels", "trace"];

const labeledGrid = grid.map(p => {
  const {setting, local} = p;
  const projected = [0, 0, 0];
  const labeled = Array.from({length: 8}, (_, errors) => {
    const k = ones[errors & 3];
    const shared = (1 - setting) * pattern(k, 2, local) + setting * pattern(2 - k, 2, local);
    const mass = shared * pattern(errors >> 2, 1, marginal(setting, local));
    const [a, b, c] = [errors & 1, errors >> 1 & 1, errors >> 2];
    projected[a !== b ? 0 : a !== c ? 1 : 2] += mass;
    return Math.log(mass);
  });
  p.triple.forEach((log, i) => assert(Math.abs(Math.exp(log) - projected[i]) < 1e-12));
  return {...p, labeled};
});

function fit(data, policy) {
  const logWeights = labeledGrid.map(p => policy === "trace" ? traceLog(data, p) :
    productLog(data.unlabeled, p.triple) + productLog(data.labeled, p.labeled));
  return posteriorMean(logWeights);
}

function summarize(schedules, heldout, fixedGroup) {
  const means = Object.fromEntries(policies.map(policy =>
    [policy, schedules.reduce((sum, runs) => sum + score(heldout, runs[policy]), 0) / schedules.length]));
  const gain = means.labels - means.trace;
  const variance = schedules.reduce((sum, runs) => {
    const delta = score(heldout, runs.labels) - score(heldout, runs.trace);
    return sum + (delta - gain) ** 2;
  }, 0) / (schedules.length - 1);
  return {fixedGroup, brier: means, traceGain: gain, pairedSE: Math.sqrt(variance / schedules.length)};
}

function evaluate({family, mask, readerCalls, cases, calibration, auditLabels}) {
  const fixture = physicalOutcomes(cases);
  const benchmarks = previous.families.find(row => row.family === family);
  const heldout = localRates.map(local => testCells(fixture, settingRate, local));
  const stationary = localRates.map((local, i) => {
    const records = seeds.map(seed => sampleRecords(seed, [{count: triples, settingRate, localRate: local}], calibration, auditLabels));
    const unlabeled = records.map(rows => fit(counts(rows, 0), "unlabeled"));
    const budgets = Object.fromEntries(auditBudgets.map(audits => {
      const schedules = records.map((rows, seedIndex) => {
        const data = counts(rows, audits);
        return {unlabeled: unlabeled[seedIndex], labels: fit(data, "labels"), trace: fit(data, "trace")};
      });
      const report = summarize(schedules, heldout[i], benchmarks.conditions[i].fixedGroup);
      return [audits, i === 1 ?
        {...report, staleAtLow: summarize(schedules, heldout[0], benchmarks.conditions[0].fixedGroup)} : report];
    }));
    return {local, budgets};
  });
  const main = stationary.map(row => row.budgets[32]);
  const keep = main.every(row => row.brier.trace <= row.fixedGroup + 0.005) &&
    main.slice(1).some(row => row.traceGain >= 0.003 && row.traceGain > 2 * row.pairedSE);
  return {family, mask, readerCalls, stationary, keep};
}

const report = {run: "065", triples, draws: seeds.length, auditBudgets, statesPerAudit: 2, gridWidth,
  families: workerFixtures("worker-audits").map(evaluate)};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
