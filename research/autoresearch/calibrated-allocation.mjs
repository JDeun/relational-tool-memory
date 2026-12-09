import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gridWidth, posteriorMean, sampleRecords, seeds} from "./audit-calibration.mjs";
import {groupLikelihood} from "./calibration-likelihood.mjs";
import {allBits, calls, ones, physicalOutcomes} from "./partial-dependence-model.mjs";
import {auditsPerRevision, current, previous, revisionLogs} from "./revision-fixtures.mjs";
import {maximumCoverage} from "./selective-risk.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const benchmark = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-069.json", import.meta.url), "utf8"));
const riskGoal = 0.1;
const coverageGoal = 0.25;
const reservedRisk = 0.09;
const layouts = [[8, 1, 1, 1], [2, 2, 2, 1, 1, 1, 1, 1], Array(calls).fill(1)];
const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;

function patternClasses(layout) {
  const forms = new Map();
  const canonicalize = counts => layout.map((size, i) =>
    counts.filter((_, j) => layout[j] === size).sort((a, b) => a - b)[i - layout.indexOf(size)]);
  for (let bits = 0; bits <= allBits; bits++) {
    let offset = 0;
    const counts = layout.map(size => {
      const count = ones[(bits >> offset) & ((1 << size) - 1)];
      offset += size;
      return count;
    });
    const ordered = canonicalize(counts);
    const complement = canonicalize(counts.map((count, i) => layout[i] - count));
    // Mirrored patterns share the same acceptance and opposite labels.
    const representative = ordered.join(",") <= complement.join(",") ? ordered : complement;
    const key = representative.join(",");
    if (!forms.has(key)) forms.set(key, {counts: representative, multiplicity: 0});
    forms.get(key).multiplicity++;
  }
  assert.equal([...forms.values()].reduce((n, row) => n + row.multiplicity, 0), 1 << calls);
  return [...forms.values()];
}

const classes = layouts.map(patternClasses);

function distribution(layout, rows, setting, local) {
  const likelihoods = layout.map(size =>
    Array.from({length: size + 1}, (_, errors) => groupLikelihood(size, errors, setting, local)));
  const entries = rows.map(({counts, multiplicity}) => {
    let zero = multiplicity / 2, one = zero;
    for (const [i, count] of counts.entries()) {
      zero *= likelihoods[i][count];
      one *= likelihoods[i][layout[i] - count];
    }
    const mass = zero + one;
    return {mass, risk: Math.min(zero, one) / mass, choice: Number(one > zero), zero, one};
  });
  assert(Math.abs(entries.reduce((mass, row) => mass + row.mass, 0) - 1) < 1e-12);
  return entries;
}

function allocate(estimated, target) {
  const acceptance = Array(estimated.length).fill(0);
  let remaining = maximumCoverage(estimated, target).coverage;
  const order = estimated.map((row, i) => ({...row, i})).sort((a, b) => a.risk - b.risk);
  for (let start = 0; start < order.length && remaining > 0;) {
    let end = start + 1;
    while (end < order.length && order[end].risk - order[start].risk <= 1e-12) end++;
    const tied = order.slice(start, end);
    const mass = tied.reduce((total, row) => total + row.mass, 0);
    const fraction = Math.min(1, remaining / mass);
    for (const {i} of tied) acceptance[i] = fraction;
    remaining -= fraction * mass;
    start = end;
  }
  return acceptance;
}

function evaluatePolicy(truth, estimated, acceptance) {
  let coverage = 0, wrong = 0;
  for (const [i, fraction] of acceptance.entries()) {
    const row = truth[i];
    coverage += fraction * row.mass;
    wrong += fraction * (estimated[i].choice ? row.zero : row.one);
  }
  return {coverage, wrong};
}

function summarize(rows) {
  const coverage = mean(rows.map(row => row.coverage));
  const wrong = mean(rows.map(row => row.wrong));
  const margins = rows.map(row => row.wrong - riskGoal * row.coverage);
  const margin = mean(margins);
  const standardError = (values, average) => Math.sqrt(values.reduce((sum, x) => sum + (x - average) ** 2, 0) /
    ((values.length - 1) * values.length));
  const coverageLower = coverage - 2 * standardError(rows.map(row => row.coverage), coverage);
  const marginUpper = margin + 2 * standardError(margins, margin);
  return {coverage, risk: coverage ? wrong / coverage : null, coverageLower, marginUpper,
    riskExceedance: rows.filter(row => row.wrong > riskGoal * row.coverage + 1e-12).length / rows.length,
    pass: coverageLower >= coverageGoal && marginUpper <= 0};
}

function measure(layout, rows, rates, phase, expectedOracle) {
  const truth = distribution(layout, rows, phase.settingRate, phase.localRate);
  const oracleCoverage = Math.min(1, maximumCoverage(truth, riskGoal).coverage);
  assert(Math.abs(oracleCoverage - expectedOracle) < 1e-9);
  const outcomes = rates.map(({setting, local}) => {
    const prediction = distribution(layout, rows, setting, local);
    const direct = prediction.map(({risk}) => Number(risk <= riskGoal));
    const average = allocate(prediction, riskGoal);
    const reserved = allocate(prediction, reservedRisk);
    return {direct: evaluatePolicy(truth, prediction, direct),
      average: evaluatePolicy(truth, prediction, average), reserved: evaluatePolicy(truth, prediction, reserved)};
  });
  const scores = Object.fromEntries(["direct", "average", "reserved"].map(policy =>
    [policy, summarize(outcomes.map(row => row[policy]))]));
  return {layout, oracleCoverage, scores};
}

function evaluate({family, mask, readerCalls, cases, calibration, auditLabels}) {
  assert.deepEqual(physicalOutcomes(cases), [{normal: 0, drifted: allBits}, {normal: allBits, drifted: 0}]);
  const ref = benchmark.families.find(row => row.family === family);
  const conditions = current.map((phase, i) => {
    const rates = seeds.map(seed => {
      const records = sampleRecords(seed, [previous, phase], calibration, auditLabels);
      return posteriorMean(revisionLogs(records.slice(0, previous.count), records.slice(previous.count)).newLogs);
    });
    const designs = layouts.map((layout, j) => {
      const matches = [...ref.conditions[i].fixedLayouts, ...ref.conditions[i].bestBySettingCount];
      const bound = matches.find(row => row.layout.join(",") === layout.join(","));
      return measure(layout, classes[j], rates, phase, bound.maxCoverage);
    });
    return {phase, designs};
  });
  const keep = [conditions[1], conditions[3]].every(row => row.designs.at(-1).scores.reserved.pass);
  return {family, mask, readerCalls, conditions, keep};
}

const report = {run: "070", previous, draws: seeds.length, auditsPerRevision, gridWidth, coverageGoal, riskGoal,
  reservedRisk, families: workerFixtures("worker-audits").map(evaluate)};
console.log(JSON.stringify(report, (_, value) => typeof value === "number" ? Number(value.toPrecision(10)) : value, 2));
