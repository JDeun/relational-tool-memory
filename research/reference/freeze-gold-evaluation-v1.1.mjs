import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdtempSync, readdirSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {sealDecision} from "./freeze-decision-v1.mjs";
import {evaluateHoldout} from "./math-parallel-pilot-v0.15.mjs";

const hex256 = /^[a-f0-9]{64}$/;
const digest = value => createHash("sha256").update(canonical(value)).digest("hex");

function goldCommitment(salt, labels) {
  assert(typeof salt === "string" && hex256.test(salt), "private evaluation salt");
  assert(Array.isArray(labels) && labels.every(row => row && typeof row.id === "string"
    && Object.keys(row).length === 2 && Number.isInteger(row.y) && row.y >= 0 && row.y < 5),
  "complete evaluation labels required");
  const sorted = [...labels].sort((a, b) => a.id < b.id ? -1 : Number(a.id > b.id));
  return digest({version: "rtm/gold-labels/1", salt, labels: sorted});
}

function evaluateGoldHoldout(directory, holdoutId, plan, support, commitment, reveal, submissionDigest) {
  assert(typeof commitment === "string" && hex256.test(commitment) && typeof reveal === "function",
    "gold evaluation commitment and reader");
  assert(submissionDigest === undefined || hex256.test(submissionDigest), "forecast submission digest");
  const score = sealDecision(plan, support);
  const identity = {version: "rtm/gold-evaluation/1", plan: score.binding, commitment};
  if (submissionDigest !== undefined) identity.submissionDigest = submissionDigest;
  const binding = digest(identity);
  return evaluateHoldout(directory, holdoutId, {binding, evaluate({salt, labels}) {
    assert.equal(goldCommitment(salt, labels), commitment, "gold label commitment mismatch");
    return {...score.evaluate(labels), binding};
  }}, reveal);
}

function check() {
  const directory = mkdtempSync(join(tmpdir(), "rtm-evaluation-gold-"));
  try {
    const plan = {alpha: .05, minGain: .01, searchGroups: ["search"],
      holdoutGroups: [{id: "heldout", queries: [{id: "q", baseline: [.2, .2, .2, .2, .2]}]}],
      candidates: [{id: "candidate", forecasts: [{id: "q", p: [.8, .05, .05, .05, .05]}]}]};
    const support = [{id: "q", totalGroups: 2, knownGroups: 2, completeScope: true}];
    const salt = "a".repeat(64), labels = [{id: "q", y: 0}];
    const commitment = goldCommitment(salt, labels);
    const run = (id, reveal) => evaluateGoldHoldout(directory, id, plan, support, commitment, reveal);

    const receipt = run("complete", () => {
      assert(readdirSync(directory).some(file => file.endsWith(".opened.json")));
      return {salt, labels};
    });
    assert.equal(receipt.results[0].possibleErrors, "0");
    assert.equal(receipt.selected, null);
    assert.throws(() => run("missing", () => ({salt, labels: [{id: "q", y: null}]})), /complete evaluation labels/);
    assert.throws(() => run("tamper", () => ({salt, labels: [{id: "q", y: 1}]})), /commitment mismatch/);
    assert.throws(() => run("tamper", () => assert.fail("reveal called twice")), /already opened/);
    assert.throws(() => evaluateHoldout(directory, "complete", sealDecision(plan, support),
      () => assert.fail("legacy evaluator reopened gold holdout")), /record conflict/);
    return {passed: 5};
  } finally {
    rmSync(directory, {recursive: true, force: true});
  }
}

export {evaluateGoldHoldout, goldCommitment};
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(check()));
}
