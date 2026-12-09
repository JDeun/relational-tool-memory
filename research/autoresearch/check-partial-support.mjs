import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {fit} from "./model.mjs";
import {fitSupportCount, summarize} from "./support-count.mjs";

const baseline = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-030.json", import.meta.url)));
const sha = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
const support = baseline.support, query = baseline.testQuery;
const worldEffect = (world, x) => (x & 1) ^ (x >> 2 & 1) ^ (world === "pair-interaction" && (x & 3) === 3 ? 1 : 0);
const positive = (world, x, mode) => worldEffect(world, x) ^ mode ? 15 / 16 : 1 / 16;
const sum = entries => entries.reduce((total, value) => total + value, 0);
const patterns = Array.from({length: 3 ** support.length}, (_, code) => support.map((x, i) => {
  const label = Math.floor(code / 3 ** i) % 3;
  return {x, y: label === 2 ? null : label};
}));
const laws = {complete: [0, 0], asymmetric: [1 / 16, 1 / 4],
  uniform: [5 / 32, 5 / 32], reversed: [1 / 4, 1 / 16]};

function training(world, seed) {
  return Array.from({length: 112}, (_, id) => {
    const entropy = Buffer.from(sha(["rtm-029", seed, id]), "hex");
    const mode = entropy[0] & 1, q = id % query;
    const draw = (x, i) => worldEffect(world, x) ^ mode ^ Number(entropy[i + 1] < 16);
    return {query: q, outcome: draw(q, support.length), rows: support.map((x, i) => ({x, y: draw(x, i)}))};
  });
}

function population(world, rows, rates) {
  return [0, 1].map(mode => rows.reduce((mass, {x, y}) => {
    const p = positive(world, x, mode);
    const likelihood = y === null ? (1 - p) * rates[0] + p * rates[1]
      : (y ? p : 1 - p) * (1 - rates[y]);
    return mass * likelihood;
  }, .5));
}

function compare(world, model, partial, rates) {
  const meter = {zeroImpute: 0, uniformComplete: 0, supportCount: 0};
  let probabilityMass = 0;
  for (const rows of patterns) {
    const weights = population(world, rows, rates);
    const mass = sum(weights);
    if (mass === 0) continue;
    probabilityMass += mass;
    const q = sum(weights.map((weight, mode) => weight * positive(world, query, mode))) / mass;
    const {known, votes} = summarize(model, rows);
    const completions = 1 << (support.length - known);
    const expected = sum(Array.from({length: completions}, (_, i) => {
      const added = i.toString(2).split("1").length - 1;
      return model.predictVotes(query, votes + added);
    })) / completions;
    const prediction = {zeroImpute: model.predictVotes(query, votes),
      uniformComplete: expected, supportCount: partial.predictCounts(query, {known, votes})};
    if (known === support.length) assert.equal(prediction.supportCount, model.predict(query, rows));
    for (const [key, p] of Object.entries(prediction)) {
      meter[key] += mass * 2 * (q * (1 - p) ** 2 + (1 - q) * p * p);
    }
  }
  assert.equal(probabilityMass, 1);
  return meter;
}

const runs = baseline.trainingDigests.map(({world, seed, digest}) => {
  const data = training(world, seed);
  assert.equal(sha(data), digest, "same training environments as run 030");
  const model = fit(data, baseline.ceiling);
  const partial = fitSupportCount(model, data);
  return {world, seed, scores: Object.fromEntries(Object.entries(laws)
    .map(([name, rates]) => [name, compare(world, model, partial, rates)]))};
});
const controls = ["zeroImpute", "uniformComplete"];
const summary = Object.fromEntries(Object.keys(laws).map(law => [law,
  Object.fromEntries([...controls, "supportCount"].map(key =>
    [key, sum(runs.map(run => run.scores[law][key])) / runs.length]))]));
const means = Object.fromEntries([...controls, "supportCount"].map(key =>
  [key, sum(Object.entries(summary).filter(([law]) => law !== "complete").map(([, scores]) => scores[key])) / 3]));
const gain = Math.min(...controls.map(key => means[key])) - means.supportCount;
const keep = gain >= .005 && Object.values(summary).every(({zeroImpute, uniformComplete, supportCount}) =>
  supportCount - Math.min(zeroImpute, uniformComplete) <= .005);
assert(Math.abs(summary.complete.supportCount - baseline.meanBrier) < 1e-15);
console.log(JSON.stringify({runs, summary, means, gain, keep,
  additionalTrainingViewsPerEnvironment: 16, countBuckets: 15, maximumCompletionReads: 16}, null, 2));
