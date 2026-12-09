import assert from "node:assert/strict";
import {csvFixtures, scopedCsv} from "./csv-relation.mjs";
import {fit} from "./model.mjs";
import {word16Episode} from "./word-codec-fixtures.mjs";

const noise = 1 / 8;
const oddsPerVote = (1 - noise) / noise;
const repetitions = [1, 8, 32];
const brier = (p, outcome) => 2 * (p - outcome) ** 2;
const mean = xs => xs.reduce((sum, x) => sum + x, 0) / xs.length;

function posterior(rows) {
  const power = rows.reduce((total, row) => total + (row.vote ? 1 : -1), 0);
  return 1 / (1 + oddsPerVote ** -power);
}

function latest(rows) {
  const roots = new Map();
  for (const row of rows) {
    const existing = roots.get(row.root);
    if (existing && existing.revision === row.revision) assert.equal(existing.vote, row.vote, "conflicting retry");
    if (!existing || row.revision > existing.revision) roots.set(row.root, row);
  }
  return [...roots.values()];
}

function dependent(outcome, deliveries) {
  const averages = {per_record: {before: 0, after: 0}, per_root: {before: 0, after: 0}};
  for (const firstError of [0, 1]) for (const secondError of [0, 1]) {
    const mass = (firstError ? noise : 1 - noise) * (secondError ? noise : 1 - noise);
    const copies = Array.from({length: deliveries}, () => ({root: "first", revision: 0, vote: outcome ^ firstError}));
    const second = {root: "second", revision: 0, vote: outcome ^ secondError};
    const observed = [...copies, second];
    const corrected = [{root: "first", revision: 1, vote: outcome}, ...copies.slice(1), second];
    assert.equal(latest(observed).length, 2);
    assert.equal(latest(corrected).find(row => row.root === "first").vote, outcome);
    for (const [key, before, after] of [["per_record", observed, corrected], ["per_root", latest(observed), latest(corrected)]]) {
      averages[key].before += mass * brier(posterior(before), outcome);
      averages[key].after += mass * brier(posterior(after), outcome);
    }
  }
  return averages;
}

function independent(outcome) {
  let perCall = 0, mistakenlyCollapsed = 0;
  for (let mask = 0; mask < 1 << 9; mask++) {
    let mass = 1;
    const rows = Array.from({length: 9}, (_, i) => {
      const error = mask >> i & 1;
      mass *= error ? noise : 1 - noise;
      return {vote: outcome ^ error};
    });
    perCall += mass * brier(posterior(rows), outcome);
    mistakenlyCollapsed += mass * brier(posterior([rows[0], rows[8]]), outcome);
  }
  return {perCall, mistakenlyCollapsed};
}

function evaluate(name, model, cases) {
  const outcomes = cases.map(item => {
    const orientation = model.vote({x: item.query, y: 0});
    const aligned = item.rows.map(row => model.vote(row) ^ orientation);
    assert(aligned.every(vote => vote === item.outcome), "controlled relation scope");
    return item.outcome;
  });
  const repeats = Object.fromEntries(repetitions.map(deliveries => {
    const measured = outcomes.map(outcome => dependent(outcome, deliveries));
    const scores = Object.fromEntries(["per_record", "per_root"].map(key => {
      const before = mean(measured.map(item => item[key].before));
      const after = mean(measured.map(item => item[key].after));
      return [key, {before, after, correctionGain: before - after}];
    }));
    return [deliveries, scores];
  }));
  assert.deepEqual(repeats[1].per_record, repeats[1].per_root);
  assert.deepEqual(repeats[8].per_root, repeats[1].per_root);
  assert.deepEqual(repeats[32].per_root, repeats[1].per_root);
  const fresh = outcomes.map(independent);
  const comparison = {perCall: mean(fresh.map(item => item.perCall)),
    mistakenlyCollapsed: mean(fresh.map(item => item.mistakenlyCollapsed))};
  assert(comparison.perCall < comparison.mistakenlyCollapsed);
  const gain = repeats[8].per_record.before - repeats[8].per_root.before;
  return {name, cases: cases.length, mask: model.selected, dependent: repeats, independent: comparison, keep: gain >= 0.01};
}

const wordTraining = Array.from({length: 48}, (_, i) => word16Episode("train", i, i % 3));
const wordTest = Array.from({length: 32}, (_, i) => word16Episode("test", i, 3));
const csv = csvFixtures();
const families = [evaluate("word", fit(wordTraining, 64), wordTest),
  evaluate("plain_csv", scopedCsv(csv.training).regular, csv.test.filter(row => !row.quotePresent))];
console.log(JSON.stringify({run: "058", noise, repetitions, simulatedIndependentRecords: 9,
  fixtureDecoderCalls: {word: (wordTraining.length + wordTest.length) * 3, csv: csv.readerCalls}, families}, null, 2));
