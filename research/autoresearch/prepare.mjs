import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {fit} from "./model.mjs";

const sha = value => createHash("sha256").update(value).digest("hex");
const seeds = [11, 23, 47];
const support = [0, 1, 2, 4];
const testQuery = 7;
const noise = 1 / 16;
const trainingSize = 112;
const ceiling = 64;
const worlds = ["main-effects", "pair-interaction"];
const bit = (value, index) => value >> index & 1;
const sum = values => values.reduce((n, value) => n + value, 0);

function effect(world, x) {
  const a = bit(x, 0), b = bit(x, 1), c = bit(x, 2);
  const base = a ^ c;
  if (world === "pair-interaction") return base ^ (a & b);
  return world === "hidden-triple" ? base ^ (a & b & c) : base;
}

function training(world, seed) {
  return Array.from({length: trainingSize}, (_, id) => {
    const entropy = Buffer.from(sha(JSON.stringify(["rtm-029", seed, id])), "hex");
    const mode = bit(entropy[0], 0), query = id % testQuery;
    const observation = (x, i) => effect(world, x) ^ mode ^ Number(entropy[i + 1] < 16);
    return {query, outcome: observation(query, support.length),
      rows: support.map((x, i) => ({x, y: observation(x, i)}))};
  });
}

function probability(world, x, mode) {
  return (effect(world, x) ^ mode) ? 1 - noise : noise;
}

function population(world) {
  return Array.from({length: 1 << support.length}, (_, signature) => {
    const rows = support.map((x, i) => ({x, y: bit(signature, i)}));
    const masses = [0, 1].map(mode => rows.reduce((m, {x, y}) => {
      const p = probability(world, x, mode);
      return m * (y ? p : 1 - p);
    }, .5));
    const mass = sum(masses);
    const positive = sum(masses.map((m, mode) => m * probability(world, testQuery, mode))) / mass;
    return {rows, mass, positive};
  });
}

function score(world, model) {
  let brier = 0, corruptBrier = 0;
  const error = (p, y) => {
    assert(Number.isFinite(p) && p >= 0 && p <= 1, "invalid forecast");
    return 2 * ((1 - y) * p * p + y * (1 - p) ** 2);
  };
  const cases = population(world);
  assert.equal(sum(cases.map(x => x.mass)), 1);
  for (const {rows, mass, positive} of cases) {
    brier += mass * error(model.predict(testQuery, rows), positive);
    corruptBrier += mass * sum(rows.map((_, i) => {
      const changed = rows.map((row, j) => i === j ? {...row, y: 1 - row.y} : row);
      return error(model.predict(testQuery, changed), positive);
    })) / rows.length;
  }
  return {brier, corruptBrier, recovery: corruptBrier - brier};
}

const runs = [], hashes = [];
for (const seed of seeds) {
  for (const world of worlds) {
    const train = training(world, seed);
    if (world === "main-effects") assert.deepEqual(train, training("hidden-triple", seed));
    const digest = sha(JSON.stringify(train));
    hashes.push({seed, world, digest});
    // A candidate receives just its training copy and cannot modify the evaluation data through it.
    const model = fit(structuredClone(train), ceiling);
    assert(Number.isInteger(model.candidates) && model.candidates > 0 && model.candidates <= ceiling);
    const report = {seed, world, selected: model.selected, candidates: model.candidates,
      trainingNll: model.trainingNll, ...score(world, model)};
    if (world === "main-effects") {
      const opposing = score("hidden-triple", model);
      report.unidentifiablePairBrier = (report.brier + opposing.brier) / 2;
      assert(report.unidentifiablePairBrier >= .5, "indistinguishable worlds: lower bound is 0.5");
    }
    runs.push(report);
  }
}
const summary = Object.fromEntries(worlds.map(world => {
  const rows = runs.filter(x => x.world === world);
  return [world, {brier: sum(rows.map(x => x.brier)) / rows.length,
    recovery: sum(rows.map(x => x.recovery)) / rows.length}];
}));
console.log(JSON.stringify({evaluatorDigest: sha(readFileSync(new URL(import.meta.url))),
  trainingDigests: hashes, support, testQuery, ceiling, runs, summary,
  meanBrier: sum(Object.values(summary).map(x => x.brier)) / worlds.length,
}, null, 2));
