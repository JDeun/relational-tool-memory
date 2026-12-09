import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import {quantize} from "../reference/freeze-decision-v1.mjs";
import {calls, families, outcome, outcomeThresholds, plannedGroup, scenarioBits, size} from "../reference/freeze-environment-v1.mjs";
import {STATUS} from "../reference/outcome-transfer-v0.1.mjs";
import {prepare, score, sha} from "./m4-gold-handoff.mjs";

const args = process.argv.slice(2);
const compareConfidence = args[0] === "--compare-confidence";
if (compareConfidence) args.shift();
const [mode, file] = args;
assert(args.length === 0 || args.length === 2 && mode === "--verify" && file,
  "usage: m4-gold-rehearsal.mjs [--compare-confidence] [--verify REPORT]");
const initial = performance.now();
const root = mkdtempSync(join(tmpdir(), "rtm-m4-gold-rehearsal-"));
const directory = join(root, "evaluator"), publicPath = join(root, "manifest.json"), submission = join(root, "forecasts.json");
const runId = compareConfidence ? "123" : "122";
const referenceSeed = index => sha(`rtm/m4-gold-rehearsal/${runId}/${index}`);
const labels = Object.keys(STATUS);
const baseline = [.2, .2, .2, .2, .2];
const probabilities = new Map();

function massesFor(bits) {
  const masses = Array(5).fill(0);
  for (let mask = 0; mask < 16; mask++) {
    const chance = outcomeThresholds.reduce((p, bound, i) => p * ((mask >> i & 1) ? bound : 65536 - bound) / 65536, 1);
    const draws = outcomeThresholds.map((bound, i) => (mask >> i & 1) ? 0 : bound);
    masses[labels.indexOf(outcome(bits, draws))] += chance;
  }
  assert.equal(masses.reduce((a, b) => a + b, 0), 1);
  return masses;
}

const smooth = masses => masses.map(p => .9995 * p + .0001);

function expected(x) {
  const key = x.join("");
  if (!probabilities.has(key)) probabilities.set(key, smooth(massesFor(x.map(v => v - 2))));
  return probabilities.get(key);
}

function population() {
  const policies = [60, 90].map(percent => ({percent, acceptedStates: 0, errorMassUnits: 0}));
  let states = 0;
  for (const family of families.final) for (let call = 0; call < calls; call++) {
    for (let pattern = 0; pattern < 32; pattern++) {
      const context = Array.from({length: 5}, (_, i) => pattern >> i & 1);
      const masses = massesFor(scenarioBits(family, "final", call, context));
      const counts = quantize(smooth(masses));
      const winner = counts.reduce((best, value, i) => value > counts[best] ? i : best, 0);
      const errorMass = (1 - masses[winner]) * 16384;
      assert(Number.isSafeInteger(errorMass));
      for (const policy of policies) if (100n * counts[winner] >= BigInt(policy.percent) * 65536n) {
        policy.acceptedStates++;
        policy.errorMassUnits += errorMass;
      }
      states++;
    }
  }
  assert.equal(states, 2048);
  assert.deepEqual(policies.map(policy => policy.acceptedStates), [2048, 1694]);
  return {states, unitsPerState: 16384, policies};
}

function publicForecasts(publicDigest) {
  const published = JSON.parse(readFileSync(publicPath, "utf8"));
  assert.deepEqual(Object.keys(published), ["schema", "groups", "commitment"]);
  const support = [], analytic = [], control = [];
  const holdoutGroups = published.groups.map(({id, queries, ...extra}) => {
    assert.deepEqual(extra, {});
    assert.equal(queries.length, calls);
    return {id, queries: queries.map(({id, x, ...extra}, i) => {
      assert.deepEqual(extra, {});
      assert(x.length === 9 && x.every(v => v === 2 || v === 3));
      if (i === 2) assert.deepEqual([x[4], x[7], x[8]], [2, 3, 3]);
      support.push({id, knownGroups: 4, totalGroups: 4, completeScope: true});
      analytic.push({id, p: expected(x)});
      if (!compareConfidence) control.push({id, p: baseline});
      return {id, baseline};
    })};
  });
  const searchGroups = Array.from({length: size.search}, (_, i) =>
    plannedGroup("search", i, sha(`rtm/m4-pilot/088/search/${i}`)).manifest.reset);
  const other = compareConfidence ? {id: "analytic-selective", forecasts: analytic} : {id: "uniform", forecasts: control};
  const plan = {searchGroups, holdoutGroups, alpha: .05, minGain: .01,
    candidates: [{id: "analytic", forecasts: analytic}, other]};
  if (compareConfidence) plan.actionConfidencePercent = {[other.id]: 90};
  writeFileSync(submission, JSON.stringify({publicDigest, plan, support}));
  return {queries: support.length, contexts: probabilities.size};
}

function subprocess() {
  const script = fileURLToPath(new URL("./m4-gold-handoff.mjs", import.meta.url));
  const remaining = Math.floor(120_000 - (performance.now() - initial));
  assert(remaining > 0, "rehearsal time cap");
  const run = spawnSync(process.execPath, [script, "score", directory, publicPath, submission],
    {encoding: "utf8", timeout: remaining});
  if (run.error) throw run.error;
  return run;
}

try {
  const {publicDigest, commitment} = prepare(directory, publicPath, referenceSeed);
  assert.throws(() => score(directory, publicPath, submission), /ENOENT/);
  const altered = join(root, "altered.json");
  writeFileSync(altered, "{}");
  assert.throws(() => score(directory, altered, submission), /public holdout digest mismatch/);
  writeFileSync(submission, JSON.stringify({publicDigest: "0".repeat(64)}));
  assert.throws(() => score(directory, publicPath, submission), /forecast submission holdout mismatch/);
  writeFileSync(submission, JSON.stringify({publicDigest, plan: {holdoutGroups: []}}));
  assert.throws(() => score(directory, publicPath, submission), /incomplete final groups/);
  const firstGroup = plannedGroup("final", 0, referenceSeed(0)).manifest.reset;
  writeFileSync(submission, JSON.stringify({publicDigest,
    plan: {holdoutGroups: Array(size.final).fill({id: firstGroup, queries: []})}}));
  assert.throws(() => score(directory, publicPath, submission), /incomplete or reordered final queries/);
  assert(!readdirSync(directory).some(file => file.endsWith(".opened.json")));
  const {queries, contexts} = publicForecasts(publicDigest);
  assert.equal(queries, size.final * calls);
  const measured = subprocess();
  assert.equal(measured.status, 0, measured.stderr);
  const receipt = JSON.parse(measured.stdout);
  assert.equal(receipt.groups, size.final);
  const [analytic, other] = receipt.results;
  if (!compareConfidence) assert(other.gain === "0" && !other.passesGain && !other.certified);
  const opened = readdirSync(directory).find(name => name.endsWith(".opened.json"));
  assert.equal(JSON.parse(readFileSync(join(directory, opened), "utf8")).binding, receipt.binding);
  const repeat = subprocess();
  assert.notEqual(repeat.status, 0);
  assert.match(repeat.stderr, /holdout already opened/);
  const report = {run: runId, groups: receipt.groups, queries, contexts, publicDigest, commitment, receipt};
  if (compareConfidence) {
    const [total, all, allErrors, selected, selectedErrors] =
      [analytic.totalWeight, analytic.accepted, analytic.possibleErrors, other.accepted, other.possibleErrors].map(BigInt);
    assert(analytic.gain === other.gain && analytic.gainDenominator === other.gainDenominator);
    assert(all === total && selected <= all);
    report.passesRegisteredSelectivePolicy = other.certified && 4n * selected >= 3n * total
      && 200n * selectedErrors <= 13n * selected
      && 200n * (allErrors * selected - selectedErrors * all) >= 3n * selected * all;
    report.population = population();
  } else report.passesRegisteredPositiveControl = analytic.certified;
  report.checks = {privateLabelsAbsentFromPublicHandoff: true, missingSubmissionRejected: true, alteredManifestRejected: true,
    mismatchedSubmissionRejected: true, missingGroupsRejected: true, missingQueriesRejected: true,
    reopenRejectedInNewProcess: true};
  const output = JSON.stringify(report, null, 2) + "\n";
  if (mode === "--verify") assert.equal(output, readFileSync(file, "utf8"));
  else process.stdout.write(output);
} finally {
  rmSync(root, {recursive: true, force: true});
}
