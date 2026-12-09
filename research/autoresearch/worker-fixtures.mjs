import assert from "node:assert/strict";
import {csvFixtures, scopedCsv} from "./csv-relation.mjs";
import {fit} from "./model.mjs";
import {decodeFailure, word16Episode, word16Failure, word16Payload} from "./word-codec-fixtures.mjs";

const withAudits = mode => mode === "worker-audits" || mode === "worker-probes";

function wordFixtures(mode) {
  let readerCalls = 0;
  const read = (...args) => {
    readerCalls++;
    return word16Failure(...args);
  };
  const training = Array.from({length: 48}, (_, i) => word16Episode("train", i, i % 3, read));
  const captured = (name, flags, bigEndian) => {
    const {bytes, word} = word16Payload(name, bigEndian);
    readerCalls += 2;
    return {bytes: bytes.toString("base64"), flags, expected: word, normal: decodeFailure(bytes, word, flags),
      drifted: decodeFailure(bytes, word, flags ^ 2)};
  };
  const jobs = (name, bigEndian, count, capture = false) => Array.from({length: count}, (_, j) => {
    const x = j % 2 * 2;
    const input = `${name}-job-${j}`;
    return capture ? {x, ...captured(input, x, bigEndian)} :
      {x, normal: read(input, x, bigEndian), drifted: read(input, x ^ 2, bigEndian)};
  });
  const cases = Array.from({length: 16}, (_, i) => {
    const support = jobs(`worker-${i}`, i % 2, 11, mode === "worker-probes");
    const id = `worker-${i}-target`;
    if (mode !== "worker-probes") return {query: 3, support, outcome: read(id, 3, i % 2)};
    const {word, bytes} = word16Payload(id, i % 2);
    readerCalls++;
    return {query: 3, support, outcome: decodeFailure(bytes, word, 3),
      target: {bytes: bytes.toString("base64"), flags: 3, expected: word},
      probes: Array.from({length: 5}, (_, j) => captured(`worker-${i}-probe-${j}`, 0, 0))};
  });
  const calibration = mode === "worker-settings" ? [] : Array.from({length: 8}, (_, i) => {
    const id = `worker-cal-${i}`;
    return {query: 3, support: jobs(id, i % 2, 3),
      ...(withAudits(mode) ? {outcome: read(`${id}-target`, 3, i % 2)} : {})};
  });
  return {model: fit(training, 64), cases, calibration, readerCalls};
}

function normalize(family, {model, cases, calibration, readerCalls}, mode, newCsv = false) {
  assert.equal(calibration.length, mode === "worker-settings" ? 0 : 8);
  assert.equal(readerCalls, newCsv ? 1256 : {"worker-settings": 512, "worker-calibration": 560, "worker-audits": 568, "worker-probes": 728}[mode]);
  assert.equal(cases.length, newCsv ? 32 : 16);
  assert.equal(cases.reduce((sum, row) => sum + row.outcome, 0), cases.length / 2);
  const align = ({query, support}) => {
    const orientation = model.vote({x: query, y: 0});
    return support.map(({x, normal, drifted}) => ({
      normal: model.vote({x, y: normal}) ^ orientation,
      drifted: model.vote({x, y: drifted}) ^ orientation,
    }));
  };
  const normalized = cases.map(({query, support, outcome, probes, target}) => {
    const aligned = align({query, support});
    assert(aligned.every(row => row.normal === outcome && row.drifted !== outcome));
    const item = {support: aligned, outcome};
    if (mode === "worker-probes") {
      assert.equal(probes.length, 5);
      assert(probes.every(({normal, drifted}) => normal === 0 && drifted === 1));
      const materialize = ({bytes, flags, normal, drifted, expected}) => ({
        bytes: Buffer.from(bytes, "base64"), flags, normal, drifted, expected,
      });
      item.trace = {supports: support.map((row, i) => ({
        ...materialize(row), normalization: row.normal ^ aligned[i].normal,
      })), probes: probes.map(materialize), target: {...target, bytes: Buffer.from(target.bytes, "base64")}};
    }
    return item;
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

export function workerFixtures(mode = "worker-settings", newCsv = false) {
  assert(!newCsv || mode === "worker-probes");
  const csv = csvFixtures(newCsv ? [mode, "080"] : [mode]);
  return [normalize("word", wordFixtures(mode), mode),
    normalize("plain_csv", {...csv, model: scopedCsv(csv.training).regular}, mode, newCsv)];
}
