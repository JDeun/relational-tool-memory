import assert from "node:assert/strict";
import {csvFixtures, isQuoteBranch, scopedCsv} from "./csv-relation.mjs";
import {digest} from "./word-codec-fixtures.mjs";
import {fit} from "./model.mjs";

const {training, test, shifted, writerCalls, readerCalls, scopeProbes, python} = csvFixtures();
assert.equal(readerCalls, 3 * scopeProbes);
assert.equal(writerCalls, readerCalls);
const pooled = fit(training, 64);
const {regular, quoteRisk, quoteBranchTraining} = scopedCsv(training);
const mean = numbers => numbers.reduce((sum, number) => sum + number, 0) / numbers.length;
const orderedKey = (item, rows) => `${Number(isQuoteBranch(item))}:${rows.map(row => row.y).join("")}`;
const orderedTable = new Map();
for (const item of training) {
  const key = orderedKey(item, item.rows);
  const entry = orderedTable.get(key) ?? {n: 0, yes: 0};
  entry.n++;
  entry.yes += item.outcome;
  orderedTable.set(key, entry);
}

const predictors = {
  pooled: (item, rows) => pooled.predict(item.query, rows),
  scoped_ordered: (item, rows) => {
    const {n, yes} = orderedTable.get(orderedKey(item, rows)) ?? {n: 0, yes: 0};
    return (yes + 1) / (n + 2);
  },
  scoped_relation: (item, rows) => isQuoteBranch(item) ? quoteRisk : regular.predict(item.query, rows),
};

function measure(items) {
  const records = items.map(item => {
    const corrupted = [0, 1].map(i => item.rows.map((row, j) => i === j ? {...row, y: 1 - row.y} : row));
    return {...item, forecast: Object.fromEntries(Object.entries(predictors).map(([name, predict]) => [name, {
      clean: predict(item, item.rows), corrupted: corrupted.map(rows => predict(item, rows)),
    }]))};
  });
  const scores = Object.fromEntries(Object.keys(predictors).map(name => {
    const brier = (p, y) => 2 * (p - y) ** 2;
    const clean = mean(records.map(item => brier(item.forecast[name].clean, item.outcome)));
    const dirty = [0, 1].map(i => mean(records.map(item => brier(item.forecast[name].corrupted[i], item.outcome))));
    return [name, {correctedBrier: clean, corruptedBrier: dirty, correctionGain: mean(dirty) - clean}];
  }));
  return {records, scores};
}

const heldout = measure(test), stress = measure(shifted);
const candidate = heldout.scores.scoped_relation;
const keep = Math.min(heldout.scores.pooled.correctedBrier, heldout.scores.scoped_ordered.correctedBrier)
  - candidate.correctedBrier >= 0.05 && candidate.correctionGain >= 0.05;
console.log(JSON.stringify({run: "054", python, trainingDigest: digest(training).toString("hex"),
  trainingEnvironments: training.length, quoteBranchTraining, writerCalls, readerCalls, scopeProbes,
  selectedMasks: {pooled: pooled.selected, regular: regular.selected}, quoteRisk, keep,
  heldout, shifted: stress}, null, 2));
