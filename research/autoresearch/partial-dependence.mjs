import assert from "node:assert/strict";
import {workerFixtures} from "./worker-fixtures.mjs";

const settingRate = 1 / 8;
const localRate = 1 / 4;
const shared = 8;
const calls = 11;
const sharedBits = (1 << shared) - 1;
const allBits = (1 << calls) - 1;
const settings = [sharedBits, 1 << 8, 1 << 9, 1 << 10];
const ones = [0];
for (let bits = 1; bits <= allBits; bits++) ones.push(ones[bits >> 1] + (bits & 1));

const marginal = (rho, q) => rho * (1 - q) + (1 - rho) * q;
const pattern = (errors, size, rate) => rate ** errors * (1 - rate) ** (size - errors);
const probability = odds => odds / (1 + odds);
const likelihoodRatio = (yes, count, error) => ((1 - error) / error) ** (2 * yes - count);
const brier = (p, y) => 2 * (p - y) ** 2;

function groupRatio(yes, rho, q) {
  const a = pattern(shared - yes, shared, q);
  const b = pattern(yes, shared, q);
  return ((1 - rho) * a + rho * b) / ((1 - rho) * b + rho * a);
}

// The data distribution sums explicit worker and job fault assignments.
function distribution({normal, drifted}, q) {
  const observed = new Float64Array(allBits + 1);
  const audited = new Float64Array(allBits + 1);
  for (let workers = 0; workers < 1 << settings.length; workers++) {
    const workerMass = pattern(ones[workers], settings.length, settingRate);
    const workerBits = settings.reduce((bits, mask, i) => workers & (1 << i) ? bits | mask : bits, 0);
    for (let local = 0; local <= allBits; local++) {
      const errors = (workerBits ^ local) & (normal ^ drifted);
      const bits = normal ^ errors;
      const mass = workerMass * pattern(ones[local], calls, q);
      observed[bits] += mass;
      if (workers & 1) audited[bits] += mass / settingRate;
    }
  }
  for (const masses of [observed, audited]) {
    assert(Math.abs(masses.reduce((total, mass) => total + mass, 0) - 1) < 1e-12);
  }
  return {observed, audited};
}

const independentError = marginal(settingRate, localRate);
const localMajorityWrong = ones.slice(0, sharedBits + 1).reduce((sum, count) =>
  sum + (count > shared / 2 ? pattern(count, shared, localRate) : 0), 0);
const localMajorityTie = ones.slice(0, sharedBits + 1).reduce((sum, count) =>
  sum + (count === shared / 2 ? pattern(count, shared, localRate) : 0), 0);
const majorityError = marginal(settingRate, localMajorityWrong / (1 - localMajorityTie));

const predictions = ones.map((totalYes, bits) => {
  const groupYes = ones[bits & sharedBits];
  const separateYes = totalYes - groupYes;
  const separateOdds = likelihoodRatio(separateYes, calls - shared, independentError);
  const majoritySign = Math.sign(groupYes - shared / 2);
  const independentLimit = probability(groupRatio(groupYes, 0, localRate) *
    likelihoodRatio(separateYes, calls - shared, localRate));
  assert(Math.abs(independentLimit - probability(likelihoodRatio(totalYes, calls, localRate))) < 1e-12);
  return {
    independent: probability(likelihoodRatio(totalYes, calls, independentError)),
    majority: probability(separateOdds * likelihoodRatio((majoritySign + 1) / 2, 1, majorityError)),
    full: probability(separateOdds * groupRatio(groupYes, settingRate, localRate)),
    invalidate: probability(separateOdds),
    reverse: probability(separateOdds * likelihoodRatio(shared - groupYes, shared, localRate)),
  };
});

// Verify the candidate likelihood against the independently enumerated distribution.
function verifyPosterior(zero, one, policy, field) {
  for (let bits = 0; bits <= allBits; bits++) {
    const exact = one[field][bits] / (zero[field][bits] + one[field][bits]);
    assert(Math.abs(predictions[bits][policy] - exact) < 1e-12, policy);
  }
}

function scores(masses, field, policies) {
  return Object.fromEntries(policies.map(policy => [policy, masses.reduce((score, row, y) =>
    score + row[field].reduce((sum, mass, bits) => sum + mass * brier(predictions[bits][policy], y), 0) / 2, 0)]));
}

function evaluate({family, mask, readerCalls, cases}) {
  const physical = [0, 1].map(outcome => {
    const matching = cases.filter(row => row.outcome === outcome);
    assert.equal(matching.length, cases.length / 2);
    const bitPattern = (support, key) => support.reduce((bits, row, i) => bits | row[key] << i, 0);
    const [first, ...others] = matching.map(({support}) => ({
      normal: bitPattern(support, "normal"), drifted: bitPattern(support, "drifted"),
    }));
    for (const row of others) assert.deepEqual(row, first);
    return first;
  });
  const matched = physical.map(row => distribution(row, localRate));
  verifyPosterior(...matched, "full", "observed");
  verifyPosterior(...matched, "reverse", "audited");
  const before = scores(matched, "observed", ["independent", "majority", "full"]);
  const afterAudit = scores(matched, "audited", ["invalidate", "reverse"]);
  const shifted = Object.fromEntries([1 / 16, 3 / 8].map(q =>
    [q, scores(physical.map(row => distribution(row, q)), "observed", ["independent", "majority", "full"])]));
  return {family, mask, readerCalls, cases: cases.length, before, shifted, afterAudit,
    keepLikelihood: before.independent - before.full >= 0.005 && before.majority - before.full >= 0.0001,
    keepReverse: afterAudit.invalidate - afterAudit.reverse >= 0.01};
}

const report = {run: "062", settingRate, localRate, groupSizes: [8, 1, 1, 1],
  observationPatterns: allBits + 1, independentError, majorityError, families: workerFixtures().map(evaluate)};
console.log(JSON.stringify(report, (_, value) =>
  typeof value === "number" ? Number(value.toPrecision(12)) : value, 2));
