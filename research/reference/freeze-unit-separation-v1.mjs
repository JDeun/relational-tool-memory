import assert from "node:assert/strict";
import {performance} from "node:perf_hooks";
import {quantize} from "./freeze-decision-v1.mjs";
import {calls, families, missingThreshold, scenarioBits} from "./freeze-environment-v1.mjs";
import {bits, drawMass, fraction, outcomeCounts, outcomeMass, sum} from "./freeze-outcome-mass-v1.mjs";
import {STATUS} from "./outcome-transfer-v0.1.mjs";

const classes = Object.keys(STATUS);
const forecasts = counts => classes.map(label => counts.get(label) ?? 0n);
const quantized = counts => quantize(counts.map(n => Number(n) / Number(outcomeMass)));

function brier(counts, label) {
  return sum(counts.map((n, i) => (n - (i === label ? outcomeMass : 0n)) ** 2n));
}

function evaluate(split, matchUnits = false) {
  const perFamily = [];
  let excess = 0n, maxExcess = 0n, observedExcess = 0n, observedCases = 0n;
  for (const family of families[split]) {
    const cohort = {family, contexts: 0, unitMatches: 0, different: 0, quantizedDifferent: 0};
    for (let call = 0; call < calls; call++) {
      for (let context = 0; context < 32; context++) {
        const x = scenarioBits(family, split, call, bits(context, 5));
        if (matchUnits) x[1] = x[2];
        const mismatched = x.slice();
        mismatched[1] = x[2] ^ 1;
        const actual = forecasts(outcomeCounts(x));
        const ablated = forecasts(outcomeCounts(mismatched));
        const regret = sum(actual.map((p, i) => (p - ablated[i]) ** 2n));
        let verified = 0n;
        for (const [y, label] of classes.entries()) {
          const delta = brier(ablated, y) - brier(actual, y);
          const observed = actual[y] * (drawMass - BigInt(missingThreshold(label)));
          observedExcess += observed * delta;
          observedCases += observed;
          verified += actual[y] * delta;
        }
        assert.equal(verified, regret * outcomeMass);
        excess += regret;
        if (regret > maxExcess) maxExcess = regret;
        cohort.contexts++;
        cohort.unitMatches += Number(x[1] === x[2]);
        cohort.different += Number(regret !== 0n);
        const qa = quantized(actual), qb = quantized(ablated);
        cohort.quantizedDifferent += Number(qa.some((p, i) => p !== qb[i]));
      }
    }
    perFamily.push(cohort);
  }
  const totals = Object.fromEntries(["contexts", "unitMatches", "different", "quantizedDifferent"].map(key =>
    [key, perFamily.reduce((n, row) => n + row[key], 0)]));
  const scale = outcomeMass ** 2n;
  return {...totals, perFamily, completeBrierExcess: fraction(excess, BigInt(totals.contexts) * scale),
    maximumContextExcess: fraction(maxExcess, scale), observedBrierExcess: fraction(observedExcess, observedCases * scale)};
}

const started = performance.now();
const splits = Object.fromEntries(Object.keys(families).map(split => [split, evaluate(split)]));
const matchedSearch = evaluate("search", true);
for (const split of Object.keys(families)) assert.equal(splits[split].contexts, families[split].length * 16 * 32);
const cannotSeparateInSearch = splits.search.different === 0 && splits.search.quantizedDifferent === 0;
const mattersInFinal = splits.final.quantizedDifferent > 0 && splits.final.completeBrierExcess.value >= 0.01;
assert(performance.now() - started <= 30_000, "CPU cap exceeded");
console.log(JSON.stringify({run: "087", splits, matchedSearch, cannotSeparateInSearch, mattersInFinal}, null, 2));
