import assert from "node:assert/strict";
import {csvFixtures, scopedCsv} from "./csv-relation.mjs";
import {fit} from "./model.mjs";
import {word16Episode, word16Failure} from "./word-codec-fixtures.mjs";

function wordFixtures(withCalibration) {
  let readerCalls = 0;
  const read = (...args) => {
    readerCalls++;
    return word16Failure(...args);
  };
  const training = Array.from({length: 48}, (_, i) => word16Episode("train", i, i % 3, read));
  const jobs = (name, mode, count) => Array.from({length: count}, (_, j) => {
    const x = j % 2 * 2;
    const input = `${name}-job-${j}`;
    return {x, normal: read(input, x, mode), drifted: read(input, x ^ 2, mode)};
  });
  const cases = Array.from({length: 16}, (_, i) => {
    const support = jobs(`worker-${i}`, i % 2, 11);
    return {query: 3, support, outcome: read(`worker-${i}-target`, 3, i % 2)};
  });
  const calibration = withCalibration ? Array.from({length: 8}, (_, i) =>
    ({query: 3, support: jobs(`worker-cal-${i}`, i % 2, 3)})) : [];
  return {model: fit(training, 64), cases, calibration, readerCalls};
}

function normalize(family, {model, cases, calibration, readerCalls}, withCalibration) {
  assert.equal(calibration.length, withCalibration ? 8 : 0);
  assert.equal(readerCalls, withCalibration ? 560 : 512);
  assert.equal(cases.length, 16);
  assert.equal(cases.reduce((sum, row) => sum + row.outcome, 0), cases.length / 2);
  const align = ({query, support}) => {
    const orientation = model.vote({x: query, y: 0});
    return support.map(({x, normal, drifted}) => ({
      normal: model.vote({x, y: normal}) ^ orientation,
      drifted: model.vote({x, y: drifted}) ^ orientation,
    }));
  };
  const normalized = cases.map(({query, support, outcome}) => {
    const aligned = align({query, support});
    assert(aligned.every(row => row.normal === outcome && row.drifted !== outcome));
    return {support: aligned, outcome};
  });
  return {family, mask: model.selected, readerCalls, cases: normalized, calibration: calibration.map(align)};
}

export function workerFixtures(withCalibration = false) {
  const csv = csvFixtures([withCalibration ? "worker-calibration" : "worker-settings"]);
  return [normalize("word", wordFixtures(withCalibration), withCalibration),
    normalize("plain_csv", {...csv, model: scopedCsv(csv.training).regular}, withCalibration)];
}
