import assert from "node:assert/strict";
import {generateKeyPairSync, sign} from "node:crypto";
import {mkdtempSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {sourceVerifier} from "../reference/freeze-input-v1.mjs";
import {fixture} from "../reference/math-parallel-pilot-v0.11.mjs";
import {openJournal} from "../reference/math-parallel-pilot-v0.15.mjs";
import {partialEvidenceState} from "./evidence-state.mjs";
import {fit} from "./model.mjs";
import {fitSupportCount} from "./support-count.mjs";

const support = [0, 1, 2, 4];
const captures = ["a00", "a01", "a10", "a11"];
const key = id => canonical(["s", id]);
const effect = x => (x & 1) ^ (x >> 2 & 1) ^ Number((x & 3) === 3);
const training = Array.from({length: 14}, (_, i) => {
  const mode = i % 2, query = Math.floor(i / 2);
  return {query, outcome: effect(query) ^ mode, rows: support.map(x => ({x, y: effect(x) ^ mode}))};
});
const complete = fit(training, 64);
assert.equal(complete.selected, 13);
const partial = fitSupportCount(complete, training);

function project(ledger, cutoff = ledger.size) {
  const {active} = ledger.snapshot(cutoff);
  const byRevision = new Map(active.map(row => [row.revision, row]));
  return new Map(active.filter(row => row.kind === "observation" && captures.some(id => key(id) === row.entity))
    .map(row => {
      const raw = byRevision.get(row.captureRevision).data.raw;
      const x = Number(raw.auth === "invalid") + 2 * Number(raw.network === "offline")
        + 4 * Number(raw.actionShape === "two");
      return [row.entity, {id: row.entity, x, y: row.status === null ? null : Number(row.status !== "OK")}];
    }));
}

const directory = mkdtempSync(join(tmpdir(), "rtm-signed-partial-"));
try {
  const ledger = openJournal(directory);
  fixture(ledger);
  const {publicKey, privateKey} = generateKeyPairSync("ed25519");
  const release = "a".repeat(64);
  const source = sourceVerifier(release, [{id: "collector", namespace: "s",
    publicKey: publicKey.export({type: "spki", format: "pem"}), operations: ["correct", "retract"]}]);
  const wire = (command, args) => {
    const body = {release, source: "collector", namespace: "s", command, args};
    return {body, signature: sign(null, Buffer.from(canonical(body)), privateKey).toString("hex")};
  };
  const steps = [
    {id: "a00", at: 5, packet: wire("correct", ["a00", "a00r1", "a00r2", {status: null}, "mark missing"])},
    {id: "a00", at: 6, packet: wire("correct", ["a00", "a00r2", "a00r3", {status: "OK"}, "label restored"])},
    {id: "a01", at: 7, packet: wire("correct", ["a01", "a01r1", "a01r2", {status: "OTHER_ERROR"}, "label corrected"])},
    {id: "a11", at: 8, packet: wire("retract", ["a11", "a11r1", "withdrawn evidence"])},
  ];
  let transformations = 0, comparisons = 0;
  const metered = {...partial, vote(row) { transformations++; return partial.vote(row); }};
  const predictAll = state => Array.from({length: 8}, (_, query) => state.predict(query));
  const replay = (store, seq = store.size) => partialEvidenceState(partial, [...project(store, seq).values()]);
  let state = partialEvidenceState(metered, [...project(ledger).values()]);
  const history = [{seq: ledger.size, outputs: predictAll(state)}], changes = [];
  for (const {id, at, packet} of steps) {
    const before = project(ledger).get(key(id));
    const head = ledger.size;
    assert.throws(() => source.apply(ledger, {...packet, signature: "0".repeat(128)}, at), /source signature/);
    assert.equal(ledger.size, head);
    const seq = source.apply(ledger, packet, at);
    assert.equal(seq, head + 1);
    const after = project(ledger).get(key(id)) ?? null;
    transformations = 0;
    state = state.replace(before, after);
    const count = Number(before.y !== null) + Number(after !== null && after.y !== null);
    assert.equal(transformations, count);
    const full = replay(ledger);
    assert.deepEqual([state.size, state.known, state.votes], [full.size, full.known, full.votes]);
    const outputs = predictAll(state);
    assert.deepEqual(outputs, predictAll(full));
    comparisons += outputs.length;
    assert.equal(source.apply(ledger, packet, at), seq);
    assert.equal(ledger.size, seq);
    history.push({seq, outputs});
    changes.push({size: state.size, known: state.known, transformations: count});
  }
  assert.throws(() => state.replace({id: "a", x: 0, y: 0}, {id: "a", x: 1, y: 0}), /changed descriptor/);
  const head = {seq: ledger.size, prefixIdentity: ledger.prefixIdentity()};
  const restarted = openJournal(directory, head);
  for (const {seq, outputs} of history) {
    assert.deepEqual(predictAll(replay(restarted, seq)), outputs);
    comparisons += outputs.length;
  }
  console.log(JSON.stringify({signedChanges: changes, historicalViews: history.length, comparisons,
    rejectedSignatures: steps.length, idempotentReplays: steps.length}, null, 2));
} finally {
  rmSync(directory, {recursive: true, force: true});
}
