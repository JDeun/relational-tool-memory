import assert from "node:assert/strict";
import {dependentFixtures, recordingNoise} from "./dependence-fixtures.mjs";
import {lineagePattern} from "./dependence-model.mjs";

const fractions = [0, 0.1, 0.5, 0.9, 1];
const names = ["independent", "mixture", "interval"];
const decision = (low, high) => high <= 0.1 ? 0 : low >= 0.9 ? 1 : null;

function interval(bits) {
  const pattern = lineagePattern(bits);
  const lower = Math.min(pattern.independent, pattern.copied ?? pattern.independent);
  const upper = Math.max(pattern.independent, pattern.copied ?? pattern.independent);
  return {...pattern, lower, upper, actions: {
    independent: decision(pattern.independent, pattern.independent),
    mixture: decision(pattern.mixture, pattern.mixture), interval: decision(lower, upper),
  }};
}

const patterns = Array.from({length: 1 << 11}, (_, mask) => interval(Array.from({length: 11}, (_, i) => mask >> i & 1)));

function worstConditionalError(name) {
  return Math.max(...patterns.map(item => {
    const action = item.actions[name];
    return action === null ? 0 : action === 0 ? item.upper : 1 - item.lower;
  }));
}

function evaluate(copyFraction, labels) {
  const tally = Object.fromEntries(names.map(name => [name, {coverage: 0, wrong: 0}]));
  let mass = 0;
  for (const target of labels) for (const item of patterns) {
    const {perCall, copied} = item.likelihoods[target];
    const weight = ((1 - copyFraction) * perCall + copyFraction * copied) / labels.length;
    mass += weight;
    for (const name of names) {
      const action = item.actions[name];
      if (action === null) continue;
      tally[name].coverage += weight;
      if (action !== target) tally[name].wrong += weight;
    }
  }
  assert(Math.abs(mass - 1) < 1e-12);
  return Object.fromEntries(names.map(name => [name, {coverage: tally[name].coverage,
    risk: tally[name].wrong / tally[name].coverage}]));
}

const {families} = dependentFixtures();
const worst = Object.fromEntries(names.map(name => [name, worstConditionalError(name)]));
const results = families.map(({name, labels}) => {
  const byCopyFraction = Object.fromEntries(fractions.map(fraction => [fraction, evaluate(fraction, labels)]));
  const keep = worst.interval <= 0.1 && Object.values(byCopyFraction).every(values =>
    values.interval.coverage >= 0.5 && values.interval.risk <= 0.1);
  return {name, cases: labels.length, byCopyFraction, keep};
});
const witness = interval([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]);
console.log(JSON.stringify({run: "060", recordingNoise, patterns: patterns.length, worstConditionalError: worst,
  witness: {lower: witness.lower, upper: witness.upper, actions: witness.actions}, results}, null, 2));
