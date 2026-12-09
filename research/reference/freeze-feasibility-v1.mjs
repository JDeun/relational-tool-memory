import assert from "node:assert/strict";
import {calls, families, missingThreshold, outcome, outcomeThresholds, scenarioBits, size}
  from "./freeze-environment-v1.mjs";

const drawMass = 65536n;
const outcomeMass = drawMass ** 4n;
const correctMass = outcomeMass * drawMass;
const bits = (value, width) => Array.from({length: width}, (_, i) => value >> i & 1);
const sum = values => values.reduce((total, value) => total + value, 0n);

// An independent uniform draw has exactly two relevant states at each threshold.
const outcomes = Array.from({length: 16}, (_, mask) => {
  const sides = bits(mask, 4);
  return {
    draw: sides.map((high, i) => high ? outcomeThresholds[i] : 0),
    mass: outcomeThresholds.reduce((n, threshold, i) =>
      n * (sides[i] ? drawMass - BigInt(threshold) : BigInt(threshold)), 1n),
  };
});
assert.equal(sum(outcomes.map(event => event.mass)), outcomeMass);

const observed = [], full = [];
for (const family of families.final) {
  for (let call = 0; call < calls; call++) {
    for (let context = 0; context < 32; context++) {
      const x = scenarioBits(family, "final", call, bits(context, 5));
      const classes = new Map();
      for (const {draw, mass} of outcomes) {
        const label = outcome(x, draw);
        classes.set(label, (classes.get(label) ?? 0n) + mass);
      }
      assert.equal(sum([...classes.values()]), outcomeMass);
      let bestObserved = 0n, bestFull = 0n;
      for (const [label, mass] of classes) {
        const visible = mass * (drawMass - BigInt(missingThreshold(label)));
        if (visible > bestObserved) bestObserved = visible;
        if (mass * drawMass > bestFull) bestFull = mass * drawMass;
      }
      observed.push(bestObserved);
      full.push(bestFull);
    }
  }
}
assert.equal(observed.length, 2048);

function fraction(numerator, denominator) {
  let a = numerator, b = denominator;
  while (b) [a, b] = [b, a % b];
  return {numerator: String(numerator / a), denominator: String(denominator / a),
    value: Number(numerator) / Number(denominator)};
}

function envelope(correct) {
  const ranked = correct.sort((a, b) => a < b ? 1 : a > b ? -1 : 0);
  const atoms = BigInt(ranked.length);
  function riskAt(accepted) {
    const n = BigInt(accepted) * correctMass;
    return fraction(n - sum(ranked.slice(0, accepted)), n);
  }
  // Fractional acceptance of the first context that would exhaust the error budget.
  let surplus = 0n, cap = fraction(1n, 1n);
  for (let i = 0; i < ranked.length; i++) {
    const increment = 10n * ranked[i] - 9n * correctMass;
    if (surplus + increment < 0n) {
      cap = fraction(BigInt(i) * -increment + surplus, atoms * -increment);
      break;
    }
    surplus += increment;
  }
  return {minimumRiskAt25PercentCoverage: riskAt(ranked.length / 4),
    minimumRiskAt50PercentCoverage: riskAt(ranked.length / 2),
    maximumCoverageAt10PercentRisk: cap};
}

const masked = envelope(observed);
const complete = envelope(full);
const risk = masked.minimumRiskAt25PercentCoverage;
const coverage = masked.maximumCoverageAt10PercentRisk;
assert(10n * BigInt(risk.numerator) > BigInt(risk.denominator));
assert(4n * BigInt(coverage.numerator) < BigInt(coverage.denominator));
const riskAtHalf = complete.minimumRiskAt50PercentCoverage.value;
const e = Math.sqrt(Math.ceil(Math.log2(60 * 8)) / (2 * size.final));
const marginAtHalf = .5 * (1 - 10 * riskAtHalf) - 11 * e;
assert(marginAtHalf > 0 && .5 - .25 > e);
console.log(JSON.stringify({finalFamilies: families.final, callsPerReset: calls, contexts: observed.length,
  masked, complete, completeAtHalfCoverage: {groups: size.final, comparisons: 8,
    radius: e, expectedRiskGateMargin: marginAtHalf, expectedCoverageGateMargin: .5 - .25 - e}
}, null, 2));
