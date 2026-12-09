import assert from "node:assert/strict";
import {csvFixtures, scopedCsv} from "./csv-relation.mjs";
import {fit} from "./model.mjs";
import {word16Episode, word16Failure} from "./word-codec-fixtures.mjs";

const withAudits = mode => mode === "worker-audits" || mode === "worker-probes";

function wordFixtures(mode) {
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
    const item = {query: 3, support, outcome: read(`worker-${i}-target`, 3, i % 2)};
    if (mode === "worker-probes") {
      item.probes = Array.from({length: 5}, (_, j) => {
        const id = `worker-${i}-probe-${j}`;
        return {normal: read(id, 0, 0), drifted: read(id, 2, 0)};
      });
    }
    return item;
  });
  const calibration = mode === "worker-settings" ? [] : Array.from({length: 8}, (_, i) => {
    const id = `worker-cal-${i}`;
    return {query: 3, support: jobs(id, i % 2, 3),
      ...(withAudits(mode) ? {outcome: read(`${id}-target`, 3, i % 2)} : {})};
  });
  return {model: fit(training, 64), cases, calibration, readerCalls};
}

function normalize(family, {model, cases, calibration, readerCalls}, mode) {
  assert.equal(calibration.length, mode === "worker-settings" ? 0 : 8);
  assert.equal(readerCalls, {"worker-settings": 512, "worker-calibration": 560, "worker-audits": 568, "worker-probes": 728}[mode]);
  assert.equal(cases.length, 16);
  assert.equal(cases.reduce((sum, row) => sum + row.outcome, 0), cases.length / 2);
  const align = ({query, support}) => {
    const orientation = model.vote({x: query, y: 0});
    return support.map(({x, normal, drifted}) => ({
      normal: model.vote({x, y: normal}) ^ orientation,
      drifted: model.vote({x, y: drifted}) ^ orientation,
    }));
  };
  const normalized = cases.map(({query, support, outcome, probes}) => {
    const aligned = align({query, support});
    assert(aligned.every(row => row.normal === outcome && row.drifted !== outcome));
    if (mode === "worker-probes") {
      assert.deepEqual(probes, Array.from({length: 5}, () => ({normal: 0, drifted: 1})));
    }
    return {support: aligned, outcome};
  });
  const result = {family, mask: model.selected, readerCalls, cases: normalized, calibration: calibration.map(align)};
  if (withAudits(mode)) {
    result.auditLabels = calibration.map((row, i) => {
      assert(result.calibration[i].every(job => job.normal === row.outcome));
      return row.outcome;
    });
  }
  return result;
}

export function workerFixtures(mode = "worker-settings") {
  const csv = csvFixtures([mode]);
  return [normalize("word", wordFixtures(mode), mode),
    normalize("plain_csv", {...csv, model: scopedCsv(csv.training).regular}, mode)];
}
