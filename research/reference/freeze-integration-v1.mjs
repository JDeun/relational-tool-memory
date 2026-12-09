import assert from "node:assert/strict";
import {generateKeyPairSync, sign} from "node:crypto";
import {mkdirSync, mkdtempSync, readFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {openJournal, evaluateHoldout} from "./math-parallel-pilot-v0.15.mjs";
import {FrozenEvidencePolicy, weightedForward} from "./math-parallel-pilot-v0.7.mjs";
import {fixture} from "./math-parallel-pilot-v0.11.mjs";
import {mergeOnce} from "./math-parallel-pilot-v0.12.mjs";
import {durableTrial, recoverPublication} from "./math-parallel-pilot-v0.13.mjs";
import {sourceVerifier} from "./freeze-input-v1.mjs";
import {sealDecision} from "./freeze-decision-v1.mjs";

function run() {
  const directory = mkdtempSync(join(tmpdir(), "rtm-frozen-integration-"));
  try {
    const journal = join(directory, "events");
    const receipts = join(directory, "receipts");
    const path = join(directory, "publication.json");
    mkdirSync(journal);
    mkdirSync(receipts);
    const ledger = openJournal(journal), f = fixture(ledger);
    const options = {...f.options, mode: "compress", config: {lambda: .01, retain: .01, minGain: .0001}};
    const trial = durableTrial(options);
    const {publicKey, privateKey} = generateKeyPairSync("ed25519");
    const release = "a".repeat(64);
    const source = sourceVerifier(release, [{id: "collector", namespace: "s",
      publicKey: publicKey.export({type: "spki", format: "pem"}), operations: ["correct"]}]);
    const corrected = {release, source: "collector", namespace: "s", command: "correct",
      args: ["a00", "a00r1", "a00r2", {status: "OTHER_ERROR"}, "integration fixture"]};
    source.apply(ledger, {body: corrected,
      signature: sign(null, Buffer.from(canonical(corrected)), privateKey).toString("hex")}, 5);
    const repaired = trial.trial.repair();
    const parents = repaired.state.slots.map(slot => slot.id);
    trial.trial.propose(mergeOnce(repaired.state, ...parents));
    f.labels(["OK", "OTHER_ERROR", "OK"]);
    trial.trial.evaluate();
    trial.publish(path, ...parents);
    const current = f.probe("current", 7, 0, 0), view = f.policy.view(current);
    const expected = trial.read(current);
    const historical = ledger.view(f.Q("historical"));
    const resumed = openJournal(journal, {seq: ledger.size, prefixIdentity: ledger.prefixIdentity()});
    const policy = FrozenEvidencePolicy.recover(resumed, f.policy.identity);
    const recovered = recoverPublication({...options, ledger: resumed, policy}, readFileSync(path, "utf8"));
    assert.deepEqual(resumed.view(f.Q("historical")), historical);
    assert.deepEqual(policy.view(current), view);
    assert.deepEqual(recovered.read(current), expected);
    const baseline = weightedForward(options.params, view.query, view.rows, "A", false).p;
    const groups = new Map();
    for (const row of view.rows) {
      if (row.w > 0) groups.set(row.cluster, (groups.get(row.cluster) ?? true) && row.y !== null);
    }
    const plan = {searchGroups: ["fixture-search"], alpha: .05, minGain: .01,
      holdoutGroups: [{id: "fixture-holdout", queries: [{id: "q", baseline}]}],
      candidates: [{id: "B", forecasts: [{id: "q", p: recovered.read(current)}]}]};
    const admission = [{id: "q", knownGroups: [...groups.values()].filter(Boolean).length,
      totalGroups: groups.size, completeScope: true}];
    const result = evaluateHoldout(receipts, "fixture-release-holdout", sealDecision(plan, admission),
      () => [{id: "q", y: 0}]);
    assert.equal(result.selected, null); // One group cannot support the frozen statistical claim.
    assert.throws(() => evaluateHoldout(receipts, "fixture-release-holdout", sealDecision(plan, admission),
      () => assert.fail("unexpected label access")), /already opened/);
    return {passed: 4, tests: [
      "signed correction was committed through the persistent source ledger",
      "fresh ledger reproduces the historical view and published prediction",
      "the same frozen query and rows reach both Track A and Track B",
      "persisted exact decision refuses both inadequate evidence and a second reveal",
    ]};
  } finally {
    rmSync(directory, {recursive: true, force: true});
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(run(), null, 2));
}
