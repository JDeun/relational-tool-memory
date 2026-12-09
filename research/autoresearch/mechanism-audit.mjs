import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {testCells} from "./calibration-fixtures.mjs";
import {oneLikelihood, tripletProbabilities} from "./calibration-likelihood.mjs";
import {brier, marginal, ones, pattern, physicalOutcomes} from "./partial-dependence-model.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const previous = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-064.json", import.meta.url), "utf8"));
const settingRate = 1 / 8;
const localRates = [1 / 16, 1 / 4, 3 / 8];
const auditBudgets = [8, 32];
const triples = 128;
const seeds = Array.from({length: 512}, (_, i) =>
  createHash("sha256").update(`rtm-audit-065/${i + 1}`).digest().readUInt32BE(0) || 1);
assert.equal(new Set(seeds).size, seeds.length);
const policies = ["unlabeled", "labels", "trace"];

function sampleRecords(seed, localRate, calibration, auditLabels) {
  let state = seed;
  const sample = rate => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return Number((state >>> 0) / 2 ** 32 < rate);
  };
  return Array.from({length: triples}, (_, i) => {
    const fixture = i % calibration.length;
    const setting = [sample(settingRate), sample(settingRate)];
    const local = Array.from({length: 3}, () => sample(localRate));
    const votes = calibration[fixture].map(({normal, drifted}, j) =>
      (setting[Number(j === 2)] ^ local[j]) ? drifted : normal);
    const label = auditLabels[fixture];
    const reportedErrors = votes.reduce((bits, vote, j) => bits | (vote ^ label) << j, 0);
    const settingErrors = setting[0] + setting[1];
    const localErrors = votes.reduce((count, vote, j) => count + (vote ^ setting[Number(j === 2)] ^ label), 0);
    assert.equal(localErrors, local[0] + local[1] + local[2]);
    const disagreement = votes[0] !== votes[1] ? 0 : votes[0] !== votes[2] ? 1 : 2;
    return {disagreement, reportedErrors, settingErrors, localErrors};
  });
}

function counts(records, audits) {
  const unlabeled = [0, 0, 0], labeled = Array(8).fill(0);
  let settings = 0, local = 0;
  for (const [i, row] of records.entries()) {
    if (i >= audits) {
      unlabeled[row.disagreement]++;
      continue;
    }
    labeled[row.reportedErrors]++;
    settings += row.settingErrors;
    local += row.localErrors;
  }
  return {unlabeled, labeled, settings, local, audits};
}

function point(setting, local) {
  const triple = tripletProbabilities(setting, local);
  const projected = [0, 0, 0];
  const labeled = Array.from({length: 8}, (_, errors) => {
    const k = ones[errors & 3];
    const shared = (1 - setting) * pattern(k, 2, local) + setting * pattern(2 - k, 2, local);
    const mass = shared * pattern(errors >> 2, 1, marginal(setting, local));
    const [a, b, c] = [errors & 1, errors >> 1 & 1, errors >> 2];
    projected[a !== b ? 0 : a !== c ? 1 : 2] += mass;
    return Math.log(mass);
  });
  triple.forEach((mass, i) => assert(Math.abs(mass - projected[i]) < 1e-12));
  return {setting, local, triple: triple.map(Math.log), labeled,
    settingLog: [Math.log(setting), Math.log(1 - setting)],
    localLog: [Math.log(local), Math.log(1 - local)]};
}

const rates = Array.from({length: 20}, (_, i) => (i + 0.5) / 40);
const grid = rates.flatMap(setting => rates.map(local => point(setting, local)));
const productLog = (histogram, logs) => histogram.reduce((sum, count, i) => sum + count * logs[i], 0);
const binaryLog = (yes, count, [present, absent]) => yes * present + (count - yes) * absent;

function fit({unlabeled, labeled, settings, local, audits}, policy) {
  const logWeights = grid.map(p => {
    const base = productLog(unlabeled, p.triple);
    if (policy === "trace") return base + binaryLog(settings, 2 * audits, p.settingLog) +
      binaryLog(local, 3 * audits, p.localLog);
    return base + productLog(labeled, p.labeled);
  });
  const max = Math.max(...logWeights);
  let settingMean = 0, localMean = 0, total = 0;
  for (const [i, p] of grid.entries()) {
    const weight = Math.exp(logWeights[i] - max);
    total += weight;
    settingMean += p.setting * weight;
    localMean += p.local * weight;
  }
  return {setting: settingMean / total, local: localMean / total};
}

function score(cells, {setting, local}) {
  const likelihoods = cells.map(cell => oneLikelihood(cell, setting, local));
  return cells.reduce((sum, {outcomeMass: [zero, one]}, i) => {
    const p = likelihoods[i] / (likelihoods[i] + likelihoods[likelihoods.length - 1 - i]);
    return sum + zero * brier(p, 0) + one * brier(p, 1);
  }, 0);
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
    const records = seeds.map(seed => sampleRecords(seed, local, calibration, auditLabels));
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

const report = {run: "065", triples, draws: seeds.length, auditBudgets, statesPerAudit: 2, gridWidth: rates.length,
  families: workerFixtures("worker-audits").map(evaluate)};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
