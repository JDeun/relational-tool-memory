import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {fit} from "./model.mjs";

const digest = value => createHash("sha256").update(JSON.stringify(value)).digest();
const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
let calls = 0;

function failure(name, x, bigEndian, palindrome = false) {
  const fixture = digest(["rtm-word-codec-048", name]);
  const high = fixture[0];
  const low = palindrome ? high : (high + 1 + fixture[1] % 255) & 255;
  const word = (high << 8) + low;
  const buffer = Buffer.alloc(2);
  if (bigEndian) buffer.writeUInt16BE(word);
  else buffer.writeUInt16LE(word);
  if (x & 1) buffer.reverse();
  const decoded = x & 2 ? buffer.readUInt16BE() : buffer.readUInt16LE();
  calls++;
  return Number(decoded !== word);
}

function episode(split, index, query) {
  const id = `${split}-${index}`;
  const mode = index % 2;
  const rows = [0, 2].map(x => ({x, y: failure(`${id}-support-${x}`, x, mode)}));
  return {id, mode, query, rows, outcome: failure(`${id}-target`, query, mode)};
}

function frequency(training, key) {
  const table = new Map();
  for (const {rows, outcome} of training) {
    const k = key(rows);
    const {n, yes} = table.get(k) ?? {n: 0, yes: 0};
    table.set(k, {n: n + 1, yes: yes + outcome});
  }
  return (_query, rows) => {
    const {n, yes} = table.get(key(rows)) ?? {n: 0, yes: 0};
    return (yes + 1) / (n + 2);
  };
}

const training = Array.from({length: 48}, (_, i) => episode("train", i, i % 3));
const heldout = Array.from({length: 32}, (_, i) => episode("test", i, 3));
const shifted = heldout.map(item => ({...item, outcome: failure(`${item.id}-shifted`, item.query, item.mode, true)}));
assert(heldout.every(row => row.rows[0].y !== row.rows[1].y));
assert.equal(heldout.reduce((n, row) => n + row.outcome, 0), 16);
assert(shifted.every(row => row.outcome === 0));

const relation = fit(training, 64);
const predictors = {
  count: frequency(training, rows => rows[0].y + rows[1].y),
  ordered: frequency(training, rows => `${rows[0].y},${rows[1].y}`),
  normalized: relation.predict,
};

function measure(item) {
  const corrupted = [0, 1].map(index => item.rows.map((row, i) => i === index ? {...row, y: 1 - row.y} : row));
  return {
    id: item.id, query: item.query, rows: item.rows, outcome: item.outcome,
    forecast: Object.fromEntries(Object.entries(predictors).map(([name, predict]) => [name, {
      clean: predict(item.query, item.rows), corruptions: corrupted.map(rows => predict(item.query, rows)),
    }])),
  };
}

function summarize(records) {
  const loss = (row, p) => 2 * (p - row.outcome) ** 2;
  return Object.fromEntries(Object.keys(predictors).map(name => {
    const clean = mean(records.map(row => loss(row, row.forecast[name].clean)));
    const dirty = [0, 1].map(i => mean(records.map(row => loss(row, row.forecast[name].corruptions[i]))));
    return [name, {correctedBrier: clean, corruptedBrier: dirty, correctionGain: mean(dirty) - clean}];
  }));
}

const records = heldout.map(measure);
const stress = shifted.map(measure);
assert(records.every((row, i) => JSON.stringify(row.forecast) === JSON.stringify(stress[i].forecast)),
  "shifted target cannot participate in inference");
const clean = summarize(records);
const keep = Math.min(clean.ordered.correctedBrier, clean.count.correctedBrier) - clean.normalized.correctedBrier >= 0.10
  && clean.normalized.correctionGain >= 0.10;
assert.equal(calls, 3 * (training.length + heldout.length) + shifted.length);
console.log(JSON.stringify({run: "048", backend: "Node Buffer uint16", node: process.version,
  trainingDigest: digest(training).toString("hex"), training: training.length, test: heldout.length,
  shiftedTest: shifted.length, toolCalls: calls, selectedMask: relation.selected, candidateCount: relation.candidates,
  trainingNll: relation.trainingNll, regular: clean, shifted: summarize(stress), keep, records}, null, 2));
