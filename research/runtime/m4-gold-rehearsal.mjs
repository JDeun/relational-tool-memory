import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import {calls, outcome, outcomeThresholds, plannedGroup, size} from "../reference/freeze-environment-v1.mjs";
import {STATUS} from "../reference/outcome-transfer-v0.1.mjs";
import {prepare, score, sha} from "./m4-gold-handoff.mjs";

const initial = performance.now();
const root = mkdtempSync(join(tmpdir(), "rtm-m4-gold-rehearsal-"));
const directory = join(root, "evaluator"), publicPath = join(root, "manifest.json"), submission = join(root, "forecasts.json");
const referenceSeed = index => sha(`rtm/m4-gold-rehearsal/122/${index}`);
const labels = Object.keys(STATUS);
const baseline = [.2, .2, .2, .2, .2];
const probabilities = new Map();

function expected(x) {
  const key = x.join("");
  if (!probabilities.has(key)) {
    const masses = Array(5).fill(0);
    for (let mask = 0; mask < 16; mask++) {
      const chance = outcomeThresholds.reduce((p, bound, i) => p * ((mask >> i & 1) ? bound : 65536 - bound) / 65536, 1);
      const draws = outcomeThresholds.map((bound, i) => (mask >> i & 1) ? 0 : bound);
      masses[labels.indexOf(outcome(x.map(v => v - 2), draws))] += chance;
    }
    assert.equal(masses.reduce((a, b) => a + b, 0), 1);
    probabilities.set(key, masses.map(p => .9995 * p + .0001));
  }
  return probabilities.get(key);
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
      control.push({id, p: baseline});
      return {id, baseline};
    })};
  });
  const searchGroups = Array.from({length: size.search}, (_, i) =>
    plannedGroup("search", i, sha(`rtm/m4-pilot/088/search/${i}`)).manifest.reset);
  const plan = {searchGroups, holdoutGroups, alpha: .05, minGain: .01,
    candidates: [{id: "analytic", forecasts: analytic}, {id: "uniform", forecasts: control}]};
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
  assert.equal(receipt.selected, "analytic");
  const [analytic, uniform] = receipt.results;
  assert(analytic.passesGain && analytic.passesCoverage && analytic.passesRisk);
  assert(uniform.gain === "0" && !uniform.passesGain && !uniform.certified);
  const opened = readdirSync(directory).find(name => name.endsWith(".opened.json"));
  assert.equal(JSON.parse(readFileSync(join(directory, opened), "utf8")).binding, receipt.binding);
  const repeat = subprocess();
  assert.notEqual(repeat.status, 0);
  assert.match(repeat.stderr, /holdout already opened/);
  const report = {run: "122", groups: receipt.groups, queries, contexts, publicDigest, commitment, receipt,
    checks: {privateLabelsAbsentFromPublicHandoff: true, missingSubmissionRejected: true, alteredManifestRejected: true,
      mismatchedSubmissionRejected: true, missingGroupsRejected: true, missingQueriesRejected: true,
      reopenRejectedInNewProcess: true}};
  const output = JSON.stringify(report, null, 2) + "\n";
  const [mode, file, ...extra] = process.argv.slice(2);
  if (mode === "--verify" && file && !extra.length) assert.equal(output, readFileSync(file, "utf8"));
  else if (mode === undefined) process.stdout.write(output);
  else throw new Error("usage: m4-gold-rehearsal.mjs [--verify REPORT]");
} finally {
  rmSync(root, {recursive: true, force: true});
}
