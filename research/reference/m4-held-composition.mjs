import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {performance} from "node:perf_hooks";
import {calls, families, scenarioBits} from "./freeze-environment-v1.mjs";
import {laws, mass, probeBits, visibleLaw} from "./m4-composition-laws.mjs";
import {pilotViews} from "./m4-pilot-views.mjs";

const started = performance.now();
const bitsOf = state => Array.from({length: 9}, (_, i) => state >> (8 - i) & 1);

function distance(x) {
  const [base, shifted] = laws(x);
  return base.reduce((sum, value, i) => sum + (value - shifted[i]) ** 2, 0);
}

const observed = await pilotViews(process.stdin, {allCalls: true});
const cohorts = Object.fromEntries(Object.entries(observed.counts).map(([split, rows]) => {
  const counts = rows.map(row => row.reduce((sum, value) => sum + value, 0));
  const differing = counts.reduce((sum, count, state) => sum + (count > 0 && distance(bitsOf(state)) > 0 ? count : 0), 0);
  return [split, {calls: counts.reduce((sum, value) => sum + value, 0), differing}];
}));
cohorts.support = {calls: observed.support.length, differing: observed.support.filter(row => distance(row.x.map(v => v - 2)) > 0).length};
const identical = Object.values(cohorts).every(row => row.differing === 0);

let total = 0, affected = 0, squaredDistanceSum = 0;
for (const family of families.final) for (let call = 0; call < calls; call++) {
  for (let mask = 0; mask < 32; mask++) {
    const x = scenarioBits(family, "final", call, Array.from({length: 5}, (_, i) => mask >> i & 1));
    const squared = distance(x);
    total++;
    affected += Number(squared > 0);
    squaredDistanceSum += squared;
  }
}
assert(total === 2048 && affected > 0);
const bound = n => {
  const denominator = 4 * n * mass ** 2;
  return {numerator: squaredDistanceSum, denominator, expectedBrierRegret: squaredDistanceSum / denominator};
};
const lowerBounds = {all: bound(total), affected: bound(affected)};

const visibleReject = laws(probeBits).map(row => visibleLaw(row)[1]);
const misses = n => (1 - visibleReject[1]) ** n;
const needed = Array.from({length: 32}, (_, i) => i + 1).find(n => misses(n) <= 0.05);
assert(needed !== undefined);
const probe = {bits: probeBits, visibleReject, minimumIndependentCalls: needed, falseNegative: misses(needed),
  falseNegativeOneFewer: misses(needed - 1)};
const keep = identical && lowerBounds.affected.expectedBrierRegret >= 0.01 && visibleReject[0] === 0 && needed <= 4;
assert(performance.now() - started <= 30_000);
const output = JSON.stringify({run: "139", fixtureDigest: observed.fixtureDigest, cohorts, identical, total, affected,
  lowerBounds, probe, keep}, null, 2) + "\n";
const args = process.argv.slice(2);
if (args.length === 2 && args[0] === "--verify") assert.equal(output, readFileSync(args[1], "utf8"));
else {
  assert.equal(args.length, 0, "usage: m4-held-composition.mjs [--verify REPORT]");
  process.stdout.write(output);
}
