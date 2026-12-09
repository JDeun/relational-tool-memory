import assert from "node:assert/strict";
import {allBits, calls, ones, pattern, physicalOutcomes} from "./partial-dependence-model.mjs";
import {current} from "./revision-fixtures.mjs";
import {maximumCoverage} from "./selective-risk.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const riskGoal = 0.1;
const coverageGoal = 0.25;
const named = [[8, 1, 1, 1], [3, 3, 3, 2], Array(calls).fill(1)];

function partitions(remaining, maximum = remaining) {
  if (remaining === 0) return [[]];
  return Array.from({length: Math.min(remaining, maximum)}, (_, i) => i + 1).flatMap(size =>
    partitions(remaining - size, size).map(tail => [size, ...tail]));
}

const layouts = partitions(calls);
assert.equal(layouts.length, 56);
assert.equal(new Set(layouts.map(row => row.join(","))).size, layouts.length);

function measure(layout, settingRate, localRate) {
  const likelihoods = layout.map(size => Array.from({length: size + 1}, (_, errors) =>
    (1 - settingRate) * pattern(errors, size, localRate) +
    settingRate * pattern(size - errors, size, localRate)));
  const entries = ones.map((_, bits) => {
    let offset = 0, zero = 0.5, one = 0.5;
    for (const [i, size] of layout.entries()) {
      const count = ones[(bits >> offset) & ((1 << size) - 1)];
      zero *= likelihoods[i][count];
      one *= likelihoods[i][size - count];
      offset += size;
    }
    const mass = zero + one;
    return {mass, risk: Math.min(zero, one) / mass};
  });
  assert(Math.abs(entries.reduce((sum, {mass}) => sum + mass, 0) - 1) < 1e-12);
  const leastRisk = Math.min(...entries.map(row => row.risk));
  const largestOdds = likelihoods.reduce((odds, row) => odds * row[0] / row.at(-1), 1);
  assert(Math.abs(leastRisk - 1 / (1 + largestOdds)) < 1e-12);
  const {coverage} = maximumCoverage(entries, riskGoal);
  const directCoverage = entries.reduce((sum, row) => sum + (row.risk <= riskGoal ? row.mass : 0), 0);
  assert(coverage + 1e-12 >= directCoverage && coverage <= 1 + 1e-12);
  return {layout, leastRisk, directCoverage, maxCoverage: Math.min(1, coverage)};
}

function evaluate({family, mask, readerCalls, cases}) {
  assert.deepEqual(physicalOutcomes(cases), [{normal: 0, drifted: allBits}, {normal: allBits, drifted: 0}]);
  const conditions = current.map(({settingRate, localRate}) => {
    const all = layouts.map(layout => measure(layout, settingRate, localRate));
    const bestBySettingCount = Array.from({length: calls}, (_, i) => all.filter(row => row.layout.length === i + 1)
      .reduce((best, row) => row.maxCoverage > best.maxCoverage ? row : best));
    return {settingRate, localRate,
      fixedLayouts: named.map(layout => all.find(row => row.layout.join(",") === layout.join(","))),
      bestBySettingCount, minSettingsAtGoal: bestBySettingCount.find(row => row.maxCoverage >= coverageGoal)?.layout.length ?? null};
  });
  const settingShift = conditions.at(-1);
  const keep = settingShift.fixedLayouts[0].maxCoverage === 0 &&
    settingShift.minSettingsAtGoal !== null && settingShift.minSettingsAtGoal > named[0].length;
  return {family, mask, readerCalls, conditions, keep};
}

const report = {run: "069", supportCalls: calls, riskGoal, coverageGoal, testedLayouts: layouts.length,
  families: workerFixtures().map(evaluate)};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
