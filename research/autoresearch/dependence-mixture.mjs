import assert from "node:assert/strict";
import {dependentFixtures, recordingNoise as noise} from "./dependence-fixtures.mjs";
import {lineagePattern, priorCopy} from "./dependence-model.mjs";

const mechanisms = [0.1, 0.5, 0.9];
const brier = (p, y) => 2 * (p - y) ** 2;

const patterns = Array.from({length: 1 << 9}, (_, mask) => lineagePattern(Array.from({length: 9}, (_, i) => mask >> i & 1)));

function evaluate(copyFraction, labels) {
  const averages = {independent: 0, heuristic: 0, mixture: 0, knownLineage: 0};
  let total = 0;
  for (const target of labels) for (const item of patterns) {
    const {perCall, copied} = item.likelihoods[target];
    const a = (1 - copyFraction) * perCall / labels.length, b = copyFraction * copied / labels.length;
    for (const key of ["independent", "heuristic", "mixture"]) averages[key] += (a + b) * brier(item[key], target);
    averages.knownLineage += a * brier(item.independent, target) + b * brier(item.copied ?? 0, target);
    total += a + b;
  }
  assert(Math.abs(total - 1) < 1e-12, "recording distributions normalize");
  return averages;
}

const {families} = dependentFixtures();
const results = families.map(({name, labels}) => {
  const shifted = Object.fromEntries(mechanisms.map(fraction => [fraction, evaluate(fraction, labels)]));
  const tested = shifted[0.5];
  assert(tested.knownLineage <= tested.mixture);
  const keep = Math.min(tested.independent, tested.heuristic) - tested.mixture >= 0.001;
  return {name, cases: labels.length, scoresByCopyFraction: shifted, keep};
});
const witness = lineagePattern([1, 1, 1, 1, 1, 1, 1, 1, 0]);
console.log(JSON.stringify({run: "059", noise, priorCopy, patterns: patterns.length, ambiguousPatterns: patterns.filter(item => item.copied !== null).length,
  unanimousFirstVotesAndOppositeSecond: {independent: witness.independent, copied: witness.copied, mixture: witness.mixture}, results}, null, 2));
