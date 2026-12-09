import assert from "node:assert/strict";
import {fit} from "./model.mjs";
import {decodeFailure, digest, encodeWord, word16Episode} from "./word-codec-fixtures.mjs";

const families = ["different_edges", "equal_edges", "symmetric"];
const policies = ["ungated", "edge_probe", "full_probe"];
const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
const brier = (p, y) => 2 * (p - y) ** 2;
const training = Array.from({length: 48}, (_, i) => word16Episode("train", i, i % 3));
const relation = fit(training, 64);

function word32(name, family) {
  const [edge, middle, deltaA, deltaB] = digest(["rtm-word-scope-049", name]);
  const otherEdge = (edge + 1 + deltaA % 255) & 255;
  const otherMiddle = (middle + 1 + deltaB % 255) & 255;
  return Buffer.from([
    edge, middle, family === "symmetric" ? middle : otherMiddle,
    family === "different_edges" ? otherEdge : edge,
  ]).readUInt32BE();
}

let decoderCalls = 0;
let edgeCalls = 0;
let fullCalls = 0;

function scoreCase(family, index) {
  const id = `${family}-${index}`;
  const mode = index % 2;
  const support = [0, 2].map(x => {
    const word = word32(`${id}-example-${x}`, "different_edges");
    decoderCalls++;
    return {x, y: decodeFailure(encodeWord(word, 4, mode), word, x)};
  });
  assert.notEqual(support[0].y, support[1].y);
  const word = word32(`${id}-target`, family);
  const bytes = encodeWord(word, 4, mode);
  const query = 3;
  edgeCalls++;
  const edge = bytes[0] === bytes[3];
  fullCalls++;
  const full = bytes[0] === bytes[3] && bytes[1] === bytes[2];
  const forecasts = {};
  for (const [name, invariant] of [["ungated", false], ["edge_probe", edge], ["full_probe", full]]) {
    const predict = rows => invariant ? 0 : relation.predict(query, rows);
    const clean = predict(support);
    const corrupted = [0, 1].map(i => predict(support.map((row, j) => i === j ? {...row, y: 1 - row.y} : row)));
    forecasts[name] = {clean, corrupted};
  }
  decoderCalls++;
  const outcome = decodeFailure(bytes, word, query);
  return {id, family, query, support, edgeInvariant: edge, fullInvariant: full, outcome, forecasts};
}

function summarize(records) {
  return Object.fromEntries(policies.map(name => {
    const correctedBrier = mean(records.map(row => brier(row.forecasts[name].clean, row.outcome)));
    const correctedGain = [0, 1].map(i => mean(records.map(row => brier(row.forecasts[name].corrupted[i], row.outcome))));
    const falseCertainty = records.filter(row => row.forecasts[name].clean === 0 && row.outcome === 1).length;
    return [name, {correctedBrier, correctionGain: mean(correctedGain) - correctedBrier, falseCertainty}];
  }));
}

const records = families.flatMap(family => Array.from({length: 16}, (_, i) => scoreCase(family, i)));
assert.equal(decoderCalls, records.length * 3);
assert.equal(edgeCalls, records.length);
assert.equal(fullCalls, records.length);
assert(records.every(row => row.fullInvariant === (row.family === "symmetric")));
const all = summarize(records);
const kept = Math.min(all.ungated.correctedBrier, all.edge_probe.correctedBrier) - all.full_probe.correctedBrier >= 0.05
  && all.full_probe.falseCertainty === 0;
console.log(JSON.stringify({run: "049", trainingDigest: digest(training).toString("hex"), selectedMask: relation.selected,
  trainingCalls: training.length * 3, evaluationDecoderCalls: decoderCalls, edgeCalls, fullCalls,
  inspectedBytesUpperBounds: {edge_probe: edgeCalls * 2, full_probe: fullCalls * 4},
  overall: all, byFamily: Object.fromEntries(families.map(family => [family,
    summarize(records.filter(row => row.family === family))])), kept, records}, null, 2));
