import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {oneLikelihood, tripletProbabilities} from "./calibration-likelihood.mjs";
import {brier} from "./partial-dependence-model.mjs";

export const seeds = Array.from({length: 512}, (_, i) =>
  createHash("sha256").update(`rtm-audit-065/${i + 1}`).digest().readUInt32BE(0) || 1);
assert.equal(new Set(seeds).size, seeds.length);

export function sampleRecords(seed, phases, calibration, auditLabels) {
  let state = seed;
  const sample = rate => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return Number((state >>> 0) / 2 ** 32 < rate);
  };
  let nextFixture = 0;
  return phases.flatMap(({count, settingRate, localRate}) => Array.from({length: count}, () => {
    const fixture = nextFixture++ % calibration.length;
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
  }));
}

export function counts(records, audits) {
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

const rates = Array.from({length: 20}, (_, i) => (i + 0.5) / 40);
export const grid = rates.flatMap(setting => rates.map(local => ({setting, local,
  triple: tripletProbabilities(setting, local).map(Math.log),
  settingLog: [Math.log(setting), Math.log(1 - setting)],
  localLog: [Math.log(local), Math.log(1 - local)],
})));
export const gridWidth = rates.length;
export const productLog = (histogram, logs) => histogram.reduce((sum, count, i) => sum + count * logs[i], 0);
const binaryLog = (yes, count, [present, absent]) => yes * present + (count - yes) * absent;

export function traceLog({unlabeled, settings, local, audits}, p) {
  return productLog(unlabeled, p.triple) + binaryLog(settings, 2 * audits, p.settingLog) +
    binaryLog(local, 3 * audits, p.localLog);
}

export function posteriorMean(logWeights) {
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

export function probabilities(cells, {setting, local}) {
  const likelihoods = cells.map(cell => oneLikelihood(cell, setting, local));
  return likelihoods.map((mass, i) => mass / (mass + likelihoods[likelihoods.length - 1 - i]));
}

export function score(cells, rates) {
  const prediction = probabilities(cells, rates);
  return cells.reduce((sum, {outcomeMass: [zero, one]}, i) =>
    sum + zero * brier(prediction[i], 0) + one * brier(prediction[i], 1), 0);
}
