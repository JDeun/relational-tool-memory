import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {fileURLToPath} from "node:url";
import {groupWithProbeLikelihood} from "./calibration-likelihood.mjs";
import {allBits, calls, marginal, ones, pattern, physicalOutcomes} from "./partial-dependence-model.mjs";
import {current} from "./revision-fixtures.mjs";
import {decodeWord} from "./word-codec-fixtures.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const pairs = 5;
const riskGoal = 0.10;
const coverageGoal = 0.25;
const residualBound = 1 / 8;
const correctedError = 2 * residualBound * (1 - residualBound);
const bit = (mask, i) => mask >> i & 1;
const action = (zero, one) => {
  const p = one / (zero + one);
  return p <= riskGoal ? 0 : p >= 1 - riskGoal ? 1 : null;
};

function actualLatchedReads(family, cases) {
  const batches = cases.flatMap(({trace, outcome}, i) => trace.probes.map((probe, j) => ({
    latched: (i + j) % 2, jobs: [trace.supports[j], probe], outcome,
  })));
  let results;
  if (family === "word") {
    results = batches.map(({latched, jobs}) => {
      const override = latched << 1;
      return jobs.map(({bytes, flags, expected}) => Number(decodeWord(bytes, flags ^ override) !== expected));
    });
  } else {
    assert.equal(family, "plain_csv");
    const file = fileURLToPath(new URL("./csv-transfer-fixtures.py", import.meta.url));
    const inputs = batches.map(({latched, jobs}) => ({
      latched, jobs: jobs.map(({bytes, flags, expected}) => ({source: bytes.toString("utf8"), flags, expected})),
    }));
    const child = spawnSync(process.env.PYTHON ?? "python3", [file, "restore-latched-pairs"],
      {input: JSON.stringify(inputs), encoding: "utf8"});
    if (child.error) throw child.error;
    assert.equal(child.status, 0, child.stderr);
    const response = JSON.parse(child.stdout);
    assert.equal(response.readerCalls, batches.length * 2);
    results = response.results;
  }
  assert.equal(results.length, batches.length);
  for (const [i, scores] of results.entries()) {
    const {latched, jobs, outcome} = batches[i];
    assert.equal(scores.length, 2);
    assert.deepEqual(scores, jobs.map(job => latched ? job.drifted : job.normal));
    assert.equal(scores[0] ^ jobs[0].normalization ^ scores[1], outcome);
  }
  return {pairedRuns: batches.length, readerCalls: batches.length * 2};
}

function pairMass(bits, setting, local, lastRate) {
  const last = bit(bits, calls - 1);
  const zero = pairLikelihood(bits, setting, local, 0);
  const one = pairLikelihood(bits, setting, local, 1);
  return [zero * pattern(last, 1, lastRate) / 2, one * pattern(last ^ 1, 1, lastRate) / 2];
}

function pairLikelihood(bits, setting, local, y) {
  let mass = 1;
  for (let i = 0; i < pairs; i++) {
    mass *= groupWithProbeLikelihood(1, bit(bits, 2 * i) ^ y, bit(bits, 2 * i + 1), setting, local);
  }
  return mass;
}

function latchedDecision(bits) {
  let yes = 0;
  for (let i = 0; i < pairs; i++) yes += bit(bits, 2 * i) ^ bit(bits, 2 * i + 1);
  return action(pattern(yes, pairs, correctedError), pattern(pairs - yes, pairs, correctedError));
}

function measure(phase, residual) {
  const {settingRate, localRate} = phase;
  const lastRate = marginal(marginal(settingRate, localRate), residual);
  const splitLocal = marginal(localRate, residual);
  const sharedLatched = marginal(settingRate, localRate);
  const names = ["independent", "split", "latched", "splitMisreportedLatched"];
  const tally = Object.fromEntries(names.map(name => [name, {total: 0, coverage: 0, wrong: 0}]));
  const add = (name, masses, chosen) => {
    const row = tally[name];
    row.total += masses[0] + masses[1];
    if (chosen !== null) {
      row.coverage += masses[0] + masses[1];
      row.wrong += masses[1 - chosen];
    }
  };
  for (let bits = 0; bits <= allBits; bits++) {
    const independent = [pattern(ones[bits], calls, lastRate) / 2, pattern(calls - ones[bits], calls, lastRate) / 2];
    add("independent", independent, action(...independent));
    const last = bit(bits, calls - 1);
    const split = pairMass(bits, settingRate, splitLocal, lastRate);
    const separateGuess = action(pairLikelihood(bits, settingRate, splitLocal, 0),
      pairLikelihood(bits, settingRate, splitLocal, 1));
    add("split", split, separateGuess === last ? last : null);
    const adjustedGuess = latchedDecision(bits);
    const chosen = adjustedGuess === last ? last : null;
    add("latched", pairMass(bits, sharedLatched, residual, lastRate), chosen);
    add("splitMisreportedLatched", split, chosen);
  }
  return Object.fromEntries(names.map(name => {
    const {total, coverage, wrong} = tally[name];
    assert(Math.abs(total - 1) < 1e-12);
    return [name, {coverage, risk: coverage > 0 ? wrong / coverage : null}];
  }));
}

const conditions = [current[1], current[3]].map(phase => ({phase, residuals: [1 / 16, residualBound].map(residual =>
  ({residual, policies: measure(phase, residual)}))}));
const keep = conditions[0].residuals.every(({policies: {latched, independent}}) =>
  latched.coverage >= coverageGoal && latched.risk !== null && latched.risk <= riskGoal &&
  latched.coverage - independent.coverage >= 0.05);
const families = workerFixtures("worker-probes").map(({family, mask, readerCalls, cases}) => {
  assert.deepEqual(physicalOutcomes(cases), [{normal: 0, drifted: allBits}, {normal: allBits, drifted: 0}]);
  const physical = actualLatchedReads(family, cases);
  assert.equal(physical.pairedRuns, 80);
  assert.equal(readerCalls + physical.readerCalls, 888);
  return {family, mask, fixtureReaderCalls: readerCalls, physical};
});
const report = {run: "076", callsPerQuery: calls, pairs, riskGoal, coverageGoal, residualBound, families, conditions, keep};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
