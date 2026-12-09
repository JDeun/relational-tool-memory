import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {posteriorMean, sampleRecords, seeds} from "./audit-calibration.mjs";
import {groupLikelihood} from "./calibration-likelihood.mjs";
import {allBits, calls, marginal, ones, pattern, physicalOutcomes} from "./partial-dependence-model.mjs";
import {auditsPerRevision, current, previous, revisionLogs} from "./revision-fixtures.mjs";
import {summarizeSelective} from "./selective-risk.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const reference = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-070.json", import.meta.url), "utf8"));
const riskGoal = 0.1;
const coverageGoal = 0.25;
const paired = [2, 1, 1, 1, 1];
const designs = [
  {supports: [3, 2, 2, 2, 2], truth: "support", policies: {sameFiveSettings: "support"}, settingCount: 5},
  {supports: Array(calls).fill(1), truth: "support", policies: {independent: "support"}, settingCount: 11},
  {supports: paired, truth: "shared", policies: {conditioned: "shared", correctedXor: "xor"}, settingCount: 5},
  {supports: paired, truth: "separate", policies: {verifiedSeparate: "separate", wrongShared: "shared"}, settingCount: 10},
];

function patternClasses({supports, truth}) {
  const withProbe = truth !== "support";
  const patterns = new Map();
  const canonicalize = values => supports.map((size, i) =>
    values.filter((_, j) => supports[j] === size).sort((a, b) => a - b)[i - supports.indexOf(size)]);
  for (let bits = 0; bits <= allBits; bits++) {
    let offset = 0;
    const code = supports.map(size => {
      const count = ones[(bits >> offset) & ((1 << size) - 1)];
      offset += size;
      const probe = withProbe ? (bits >> offset++) & 1 : 0;
      return 2 * count + probe;
    });
    assert.equal(offset, calls);
    const normal = canonicalize(code);
    const mirror = canonicalize(code.map((value, i) => 2 * (supports[i] - (value >> 1)) + (value & 1)));
    const representative = normal.join(",") <= mirror.join(",") ? normal : mirror;
    const key = representative.join(",");
    if (!patterns.has(key)) patterns.set(key, {code: representative, multiplicity: 0});
    patterns.get(key).multiplicity++;
  }
  assert.equal([...patterns.values()].reduce((n, row) => n + row.multiplicity, 0), 1 << calls);
  return [...patterns.values()];
}

function likelihood(mode, size, count, probe, setting, local) {
  if (mode === "shared") {
    return (1 - setting) * pattern(count, size, local) * pattern(probe, 1, local) +
      setting * pattern(size - count, size, local) * pattern(1 - probe, 1, local);
  }
  if (mode === "xor") return groupLikelihood(size, probe ? size - count : count, local, local);
  const support = groupLikelihood(size, count, setting, local);
  return mode === "separate" ? support * pattern(probe, 1, marginal(setting, local)) : support;
}

for (const r of [0.125, 0.375]) for (const q of [0.0625, 0.25, 0.375]) {
  for (const n of [1, 2]) for (let count = 0; count <= n; count++) {
    const combined = likelihood("shared", n, count, 0, r, q) + likelihood("shared", n, n - count, 1, r, q);
    assert(Math.abs(combined - likelihood("xor", n, count, 0, r, q)) < 1e-12);
  }
}

function distribution(supports, classes, mode, {setting, local}) {
  const tables = supports.map(size => Array.from({length: 2 * (size + 1)}, (_, code) =>
    likelihood(mode, size, code >> 1, code & 1, setting, local)));
  return classes.map(({code, multiplicity}) => {
    let zero = multiplicity / 2, one = zero;
    for (const [i, value] of code.entries()) {
      zero *= tables[i][value];
      one *= tables[i][2 * (supports[i] - (value >> 1)) + (value & 1)];
    }
    return {zero, one};
  });
}

const prepared = designs.map(design => ({...design, classes: patternClasses(design)}));

function compare({supports, classes, truth, policies, settingCount}, phase, fits) {
  const actual = distribution(supports, classes, truth, {setting: phase.settingRate, local: phase.localRate});
  assert(Math.abs(actual.reduce((sum, row) => sum + row.zero + row.one, 0) - 1) < 1e-12);
  const byPolicy = Object.fromEntries(Object.entries(policies).map(([name, model]) => {
    const scores = fits.map(rates => {
      const estimates = distribution(supports, classes, model, rates);
      let coverage = 0, wrong = 0;
      for (const [i, {zero, one}] of estimates.entries()) {
        const fail = one / (zero + one);
        if (fail > riskGoal && fail < 1 - riskGoal) continue;
        coverage += actual[i].zero + actual[i].one;
        wrong += fail <= riskGoal ? actual[i].one : actual[i].zero;
      }
      return {coverage, wrong};
    });
    return [name, summarizeSelective(scores, riskGoal, coverageGoal)];
  }));
  return {supports, probeCalls: truth === "support" ? 0 : supports.length, settingCount, byPolicy};
}

function evaluate({family, mask, readerCalls, cases, calibration, auditLabels}) {
  assert.deepEqual(physicalOutcomes(cases), [{normal: 0, drifted: allBits}, {normal: allBits, drifted: 0}]);
  const baseline = reference.families.find(row => row.family === family);
  const conditions = current.map((phase, i) => {
    const fits = seeds.map(seed => {
      const records = sampleRecords(seed, [previous, phase], calibration, auditLabels);
      return posteriorMean(revisionLogs(records.slice(0, previous.count), records.slice(previous.count)).newLogs);
    });
    const rows = prepared.map(design => compare(design, phase, fits));
    const old = baseline.conditions[i].designs.at(-1).scores.direct;
    const independent = rows[1].byPolicy.independent;
    assert(Math.abs(independent.coverage - old.coverage) < 1e-9);
    assert(Math.abs(independent.risk - old.risk) < 1e-9);
    return {phase, designs: rows};
  });
  const settingShift = conditions.at(-1).designs;
  const candidate = settingShift[2].byPolicy.conditioned;
  const coverageGain = candidate.coverage - settingShift[1].byPolicy.independent.coverage;
  return {family, mask, readerCalls, conditions, coverageGain, keep: candidate.pass && coverageGain >= 0.05};
}

const report = {run: "072", supportAndProbeCalls: calls, draws: seeds.length, auditsPerRevision, riskGoal, coverageGoal,
  families: workerFixtures("worker-probes").map(evaluate)};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
