import assert from "node:assert/strict";
import {csvFixtures, scopedCsv} from "./csv-relation.mjs";
import {fit} from "./model.mjs";
import {word16Episode, word16Failure} from "./word-codec-fixtures.mjs";

function wordFixtures() {
  let readerCalls = 0;
  const read = (...args) => {
    readerCalls++;
    return word16Failure(...args);
  };
  const training = Array.from({length: 48}, (_, i) => word16Episode("train", i, i % 3, read));
  const cases = Array.from({length: 16}, (_, i) => {
    const support = Array.from({length: 11}, (_, j) => {
      const x = j % 2 * 2;
      const name = `worker-${i}-job-${j}`;
      return {x, normal: read(name, x, i % 2), drifted: read(name, x ^ 2, i % 2)};
    });
    return {query: 3, support, outcome: read(`worker-${i}-target`, 3, i % 2)};
  });
  return {model: fit(training, 64), cases, readerCalls};
}

function normalize(family, {model, cases, readerCalls}) {
  assert.equal(readerCalls, 512);
  assert.equal(cases.length, 16);
  assert.equal(cases.reduce((sum, row) => sum + row.outcome, 0), cases.length / 2);
  const normalized = cases.map(({query, support, outcome}) => {
    const orientation = model.vote({x: query, y: 0});
    const aligned = support.map(({x, normal, drifted}) => ({
      normal: model.vote({x, y: normal}) ^ orientation,
      drifted: model.vote({x, y: drifted}) ^ orientation,
    }));
    assert(aligned.every(row => row.normal === outcome && row.drifted !== outcome));
    return {support: aligned, outcome};
  });
  return {family, mask: model.selected, readerCalls, cases: normalized};
}

export function workerFixtures() {
  const csv = csvFixtures(["worker-settings"]);
  return [normalize("word", wordFixtures()),
    normalize("plain_csv", {...csv, model: scopedCsv(csv.training).regular})];
}
