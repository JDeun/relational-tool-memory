import assert from "node:assert/strict";
import {allBits, brier, calls, distribution, groupRatio, likelihoodRatio, majorityRate, marginal, ones,
  physicalOutcomes, probability, shared, sharedBits} from "./partial-dependence-model.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const settingRate = 1 / 8;
const localRate = 1 / 4;
const independentError = marginal(settingRate, localRate);
const majorityError = majorityRate(settingRate, localRate);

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
  const physical = physicalOutcomes(cases);
  const matched = physical.map(row => distribution(row, settingRate, localRate));
  verifyPosterior(...matched, "full", "observed");
  verifyPosterior(...matched, "reverse", "audited");
  const before = scores(matched, "observed", ["independent", "majority", "full"]);
  const afterAudit = scores(matched, "audited", ["invalidate", "reverse"]);
  const shifted = Object.fromEntries([1 / 16, 3 / 8].map(q =>
    [q, scores(physical.map(row => distribution(row, settingRate, q)), "observed", ["independent", "majority", "full"])]));
  return {family, mask, readerCalls, cases: cases.length, before, shifted, afterAudit,
    keepLikelihood: before.independent - before.full >= 0.005 && before.majority - before.full >= 0.0001,
    keepReverse: afterAudit.invalidate - afterAudit.reverse >= 0.01};
}

const report = {run: "062", settingRate, localRate, groupSizes: [8, 1, 1, 1],
  observationPatterns: allBits + 1, independentError, majorityError, families: workerFixtures().map(evaluate)};
console.log(JSON.stringify(report, (_, value) =>
  typeof value === "number" ? Number(value.toPrecision(12)) : value, 2));
