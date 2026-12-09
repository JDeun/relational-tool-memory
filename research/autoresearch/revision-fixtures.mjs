import assert from "node:assert/strict";
import {counts, grid, traceLog} from "./audit-calibration.mjs";

export const previous = {count: 96, settingRate: 1 / 8, localRate: 1 / 4};
export const current = [
  {count: 32, settingRate: 1 / 8, localRate: 1 / 16},
  {count: 32, settingRate: 1 / 8, localRate: 3 / 8},
  {count: 32, settingRate: 1 / 8, localRate: 1 / 4},
  {count: 32, settingRate: 3 / 8, localRate: 1 / 16},
];
export const auditsPerRevision = 16;

export function logMeanExp(logs) {
  const largest = Math.max(...logs);
  const sum = logs.reduce((total, log) => total + Math.exp(log - largest), 0);
  return largest + Math.log(sum / logs.length);
}

export function shareSetting(oldLogs, newLogs, width) {
  const bySetting = Array.from({length: width}, (_, i) =>
    logMeanExp(oldLogs.slice(i * width, (i + 1) * width)));
  return newLogs.map((log, i) => log + bySetting[Math.floor(i / width)]);
}

export function revisionLogs(oldRecords, newRecords) {
  const oldCounts = counts(oldRecords, auditsPerRevision);
  const newCounts = counts(newRecords, auditsPerRevision);
  assert.equal(oldCounts.audits + newCounts.audits, 32);
  const oldLogs = grid.map(p => traceLog(oldCounts, p));
  const newLogs = grid.map(p => traceLog(newCounts, p));
  return {oldLogs, newLogs};
}

export function paired(runs, baseline, candidate) {
  const deltas = runs.map(row => row[baseline] - row[candidate]);
  const gain = deltas.reduce((sum, delta) => sum + delta, 0) / deltas.length;
  const variance = deltas.reduce((sum, delta) => sum + (delta - gain) ** 2, 0) / (deltas.length - 1);
  return {gain, standardError: Math.sqrt(variance / deltas.length)};
}
