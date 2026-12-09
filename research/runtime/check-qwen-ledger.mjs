import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {generateKeyPairSync, sign} from "node:crypto";
import {mkdtempSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {C, shapes} from "../reference/math-backward-v0.2.mjs";
import {initialize} from "../reference/freeze-budget-v1.mjs";
import {sourceVerifier} from "../reference/freeze-input-v1.mjs";
import {FrozenEvidencePolicy} from "../reference/math-parallel-pilot-v0.7.mjs";
import {relationGraph, replay} from "../reference/math-parallel-pilot-v0.8.mjs";
import {fixture} from "../reference/math-parallel-pilot-v0.11.mjs";
import {openJournal} from "../reference/math-parallel-pilot-v0.15.mjs";

const params = initialize(11, "B");

function plan(view, history) {
  const structure = replay(params, history).at(-1);
  const result = relationGraph(params, view.query, view.rows, structure, false);
  return {kind: "B", params, query: view.query, rows: view.rows, structure,
    reference: result.mE.concat(result.mR)};
}

const directory = mkdtempSync(join(tmpdir(), "rtm-qwen-journal-"));
try {
  const ledger = openJournal(directory);
  const {Q, policy, probe} = fixture(ledger);
  const firstRef = Q("historical");
  const first = policy.view(firstRef);
  const {publicKey, privateKey} = generateKeyPairSync("ed25519");
  const release = "b".repeat(64);
  const source = sourceVerifier(release, [{id: "collector", namespace: "s",
    publicKey: publicKey.export({type: "spki", format: "pem"}), operations: ["correct"]}]);
  const body = {release, source: "collector", namespace: "s", command: "correct",
    args: ["a00", "a00r1", "a00r2", {status: "OTHER_ERROR"}, "constructed correction"]};
  const signature = sign(null, Buffer.from(canonical(body)), privateKey).toString("hex");
  const headBefore = ledger.size;
  assert.throws(() => source.apply(ledger, {body, signature: "0".repeat(128)}, 5), /source signature/);
  assert.equal(ledger.size, headBefore);
  assert.equal(source.apply(ledger, {body, signature}, 5), headBefore + 1);

  const correctedRef = probe("current", 5, 0, 0);
  const makePlans = activePolicy => {
    const original = activePolicy.view(firstRef), corrected = activePolicy.view(correctedRef);
    assert.deepEqual(original.query, corrected.query);
    const revisions = new Set(corrected.rows.map(row => row.revision));
    const projected = original.rows.filter(row => revisions.has(row.revision));
    return [plan(original, [original.rows]), plan(corrected, [projected, corrected.rows])];
  };
  const live = makePlans(policy);
  assert.deepEqual(first, policy.view(firstRef));
  assert.notDeepEqual(live[0].reference, live[1].reference);
  const head = {seq: ledger.size, prefixIdentity: ledger.prefixIdentity()};
  const recovered = openJournal(directory, head);
  const restored = makePlans(FrozenEvidencePolicy.recover(recovered, policy.identity));
  assert.deepEqual(live, restored);

  const runtime = fileURLToPath(new URL("./qwen-ledger-readout.py", import.meta.url));
  const child = spawnSync(process.env.PYTHON || "python3", [runtime], {
    input: JSON.stringify({constants: C, shapes, cases: [...live, ...restored]}),
    encoding: "utf8", maxBuffer: 4 * 1024 ** 2,
  });
  if (child.error) throw child.error;
  assert.equal(child.status, 0, child.stderr);
  console.log(JSON.stringify({run: "043", rejectedSignatures: 1, signedCorrections: 1,
    liveViews: 2, recoveredViews: 2, eligibleRows: live.map(item => item.rows.length),
    relationSlots: live.map(item => item.structure.slots.length), ...JSON.parse(child.stdout)}, null, 2));
} finally {
  rmSync(directory, {recursive: true, force: true});
}
