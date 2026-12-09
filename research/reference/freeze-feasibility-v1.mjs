import assert from "node:assert/strict";
import {calls, families, missingThreshold, scenarioBits, size} from "./freeze-environment-v1.mjs";
import {bits, drawMass, fraction, outcomeCounts, outcomeMass, sum} from "./freeze-outcome-mass-v1.mjs";

const correctMass = outcomeMass * drawMass;

const observed = [], full = [];
for (const family of families.final) {
  for (let call = 0; call < calls; call++) {
    for (let context = 0; context < 32; context++) {
      const x = scenarioBits(family, "final", call, bits(context, 5));
      const classes = outcomeCounts(x);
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
