import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {fileURLToPath} from "node:url";
import {fit} from "./model.mjs";

const path = fileURLToPath(new URL("./csv-transfer-fixtures.py", import.meta.url));

export function csvFixtures(args = []) {
  const result = spawnSync(process.env.PYTHON ?? "python3", [path, ...args], {encoding: "utf8"});
  if (result.error) throw result.error;
  assert.equal(result.status, 0, result.stderr);
  return JSON.parse(result.stdout);
}

export const isQuoteBranch = item => item.quotePresent && Boolean(item.query & 2);

export function scopedCsv(training) {
  const regular = fit(training.filter(item => !isQuoteBranch(item)), 64);
  const branch = training.filter(isQuoteBranch);
  const quoteRisk = (1 + branch.reduce((sum, item) => sum + item.outcome, 0)) / (2 + branch.length);
  return {regular, quoteRisk, quoteBranchTraining: branch.length};
}
