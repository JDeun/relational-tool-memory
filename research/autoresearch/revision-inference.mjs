import assert from "node:assert/strict";
import {grid, gridWidth, posteriorMean} from "./audit-calibration.mjs";
import {logMeanExp, shareSetting} from "./revision-fixtures.mjs";

export const hypotheses = ["pooled", "sharedSetting", "currentOnly"];
export const nearby = [3 / 16, 1 / 4].map(settingRate => ({count: 32, settingRate, localRate: 1 / 16}));

export function infer(oldLogs, newLogs) {
  const pooled = oldLogs.map((log, i) => log + newLogs[i]);
  const sharedSetting = shareSetting(oldLogs, newLogs, gridWidth);
  const means = [pooled, sharedSetting, newLogs].map(posteriorMean);
  const evidence = [logMeanExp(pooled), logMeanExp(sharedSetting), logMeanExp(oldLogs) + logMeanExp(newLogs)];
  const max = Math.max(...evidence);
  const likelihoods = evidence.map(log => Math.exp(log - max));
  const total = likelihoods.reduce((sum, value) => sum + value, 0);
  const weights = likelihoods.map(value => value / total);
  const adaptive = Object.fromEntries(["setting", "local"].map(rate =>
    [rate, means.reduce((sum, row, i) => sum + weights[i] * row[rate], 0)]));
  const selected = evidence.indexOf(max);
  return {weights, selected, rates: [...means, means[selected], adaptive]};
}

const example = grid.map(p => p.setting - p.local);
const noHistory = infer(grid.map(() => 0), example);
assert.deepEqual(noHistory.weights, hypotheses.map(() => 1 / hypotheses.length));
for (const row of noHistory.rates) for (const key of ["setting", "local"]) {
  assert(Math.abs(row[key] - noHistory.rates[0][key]) < 1e-12);
}
