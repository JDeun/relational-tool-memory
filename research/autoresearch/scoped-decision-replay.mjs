import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {createPublicKey, generateKeyPairSync, sign} from "node:crypto";
import {mkdtempSync, readFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {sourceVerifier} from "../reference/freeze-input-v1.mjs";
import {installRecord} from "../reference/immutable-record.mjs";
import {fixture} from "../reference/math-parallel-pilot-v0.11.mjs";
import {openJournal} from "../reference/math-parallel-pilot-v0.15.mjs";
import {partialEvidenceState} from "./evidence-state.mjs";
import {fit} from "./model.mjs";
import {fitSupportCount} from "./support-count.mjs";
import {decodeFailure, digest, encodeWord, word16Episode, word32} from "./word-codec-fixtures.mjs";
import {currentScope, issueScope, wordScopeContract} from "./word-scope-proof.mjs";
import {scopePayloadHash} from "./scope-receipt.mjs";

const training = Array.from({length: 48}, (_, i) => word16Episode("train", i, i % 3));
const relation = fit(training, 64);
const counts = fitSupportCount(relation, training);
const ids = ["a00", "a01"];
const capture = id => canonical(["s", id]);
const policy = {schema: "rtm/scoped-word-decision/1", knownRequired: 2, low: 0.1, high: 0.9, query: 3,
  relationMask: relation.selected, trainingDigest: digest(training).toString("hex")};
const policyDigest = digest(policy).toString("hex");
const hashText = value => scopePayloadHash(Buffer.from(value));
const decisionSchema = "rtm/scoped-decision-record/1";

function observations(ledger, cutoff = ledger.size) {
  const {active} = ledger.snapshot(cutoff);
  const byRevision = new Map(active.map(row => [row.revision, row]));
  return active.filter(row => row.kind === "observation" && ids.some(id => capture(id) === row.entity))
    .map(row => {
      const raw = byRevision.get(row.captureRevision).data.raw;
      const x = Number(raw.auth === "invalid") + 2 * Number(raw.network === "offline");
      assert.equal(x, 2 * ids.findIndex(id => capture(id) === row.entity));
      return {id: row.entity, x, y: row.status === null ? null : Number(row.status !== "OK")};
    });
}

function decide(input, receipt, authority, state) {
  const scope = currentScope(input, receipt, authority);
  if (scope === null) return {action: "HOLD", reason: "STALE", p: null};
  if (scope) return {action: "PROCEED", reason: "SYMMETRY", p: 0};
  const p = state.predict(policy.query);
  if (state.known < policy.knownRequired || (p > policy.low && p < policy.high)) return {action: "HOLD", reason: "EVIDENCE", p};
  return {action: p <= policy.low ? "PROCEED" : "SKIP", reason: "RELATION", p};
}

function recover(dir, path, trusted) {
  const bytes = readFileSync(path, "utf8");
  assert.equal(hashText(bytes), trusted.recordDigest, "decision record digest");
  const record = JSON.parse(bytes);
  assert.equal(record.schema, decisionSchema, "decision schema");
  assert.equal(record.policyDigest, policyDigest, "decision policy");
  assert.equal(record.authorityDigest, hashText(trusted.authority), "scope authority");
  assert.deepEqual(record.head, trusted.head, "bound decision journal head");
  const ledger = openJournal(dir, trusted.head);
  const authority = createPublicKey(trusted.authority);
  return record.rows.map(({cutoff, input, receipt, decision}) => {
    assert(/^[0-9a-f]{8}$/.test(input.hex), "persisted uint32 payload");
    const state = partialEvidenceState(counts, observations(ledger, cutoff));
    const current = {cutoff, known: state.known, ...decide({...input, bytes: Buffer.from(input.hex, "hex")}, receipt, authority, state)};
    assert.deepEqual(current, decision);
    return current;
  });
}

function durableReplay(root, dir, head, earlierHead, scopeKey, history) {
  const authority = scopeKey.export({type: "spki", format: "pem"});
  const record = {schema: decisionSchema, head, policyDigest, authorityDigest: hashText(authority),
    rows: history.map(({view, receipt, cutoff, current, known}) => ({
    input: {id: view.id, contract: view.contract, hex: view.bytes.toString("hex")}, receipt, cutoff,
    decision: {cutoff, known, ...current},
  }))};
  const bytes = canonical(record);
  const path = join(root, "decision.json");
  const changedPath = join(root, "edited-decision.json");
  installRecord(path, bytes);
  const edited = JSON.parse(bytes);
  edited.rows[0].input.hex = "00000000";
  installRecord(changedPath, canonical(edited));
  const trusted = {recordDigest: hashText(bytes), head, authority};

  const invoke = (file, anchor) => spawnSync(process.execPath,
    [fileURLToPath(import.meta.url), "--recover", dir, file], {input: JSON.stringify(anchor), encoding: "utf8"});
  const resumed = invoke(path, trusted);
  assert.equal(resumed.status, 0, resumed.stderr);
  assert.deepEqual(JSON.parse(resumed.stdout), record.rows.map(row => row.decision));
  const wrongKey = generateKeyPairSync("ed25519").publicKey.export({type: "spki", format: "pem"});
  const rejected = [
    [invoke(changedPath, trusted), "decision record digest"],
    [invoke(path, {...trusted, head: earlierHead}), "bound decision journal head"],
    [invoke(path, {...trusted, authority: wrongKey}), "scope authority"],
  ];
  for (const [result, message] of rejected) {
    assert.equal(result.status, 1, result.stderr);
    assert(result.stderr.includes(message), result.stderr);
  }
  return {independentProcessDecisions: record.rows.length, rejectedRecoveries: rejected.length};
}

function run(mode, durable) {
  const root = mkdtempSync(join(tmpdir(), "rtm-normalized-journal-"));
  const dir = durable ? mkdtempSync(join(root, "journal-")) : root;
  try {
    const ledger = openJournal(dir);
    fixture(ledger);
    const collector = generateKeyPairSync("ed25519"), scope = generateKeyPairSync("ed25519");
    const release = "c".repeat(64);
    const verifier = sourceVerifier(release, [{id: "collector", namespace: "s",
      publicKey: collector.publicKey.export({type: "spki", format: "pem"}), operations: ["correct", "retract"]}]);
    const makeInput = family => {
      const word = word32(`scoped-053-${mode}-${family}`, family);
      return {id: "target-word", contract: wordScopeContract, word, bytes: encodeWord(word, 4, mode)};
    };
    const oldInput = makeInput("symmetric"), input = makeInput("equal_edges");
    const oldProof = issueScope(oldInput, scope.privateKey), proof = issueScope(input, scope.privateKey);
    const truth = [0, 2].map(x => {
      const word = word32(`scoped-053-evidence-${mode}-${x}`, "different_edges");
      return decodeFailure(encodeWord(word, 4, mode), word, x);
    });
    assert.equal(truth[0] + truth[1], 1);
    assert(observations(ledger).every(row => row.y === 0));
    const id = ids[truth.indexOf(1)];
    const targetFailure = decodeFailure(input.bytes, input.word, 3);
    assert.equal(decodeFailure(oldInput.bytes, oldInput.word, 3), 0);
    let state = partialEvidenceState(counts, observations(ledger));
    const history = [];
    const audit = (view, receipt, action, reason) => {
      const cutoff = ledger.size;
      const current = decide(view, receipt, scope.publicKey, state);
      assert.equal(current.action, action);
      assert.equal(current.reason, reason);
      const full = partialEvidenceState(counts, observations(ledger, cutoff));
      assert.deepEqual([state.size, state.known, state.votes], [full.size, full.known, full.votes]);
      assert.deepEqual(current, decide(view, receipt, scope.publicKey, full));
      history.push({view, receipt, cutoff, current, known: state.known});
    };
    const revise = (command, args, time) => {
      const oldRow = observations(ledger).find(row => row.id === capture(id));
      const body = {release, source: "collector", namespace: "s", command, args};
      const signature = sign(null, Buffer.from(canonical(body)), collector.privateKey).toString("hex");
      const head = ledger.size;
      assert.equal(verifier.apply(ledger, {body, signature}, time), head + 1);
      const newRow = observations(ledger).find(row => row.id === capture(id)) ?? null;
      state = state.replace(oldRow, newRow);
    };

    audit(oldInput, oldProof, "PROCEED", "SYMMETRY");
    audit(input, oldProof, "HOLD", "STALE");
    audit(input, proof, "HOLD", "EVIDENCE");
    revise("correct", [id, `${id}r1`, `${id}r2`, {status: "OTHER_ERROR"}, "measured decoder result"], 5);
    audit(input, proof, targetFailure ? "SKIP" : "PROCEED", "RELATION");
    revise("retract", [id, `${id}r2`, "withdraw corrected observation"], 6);
    audit(input, proof, "HOLD", "EVIDENCE");

    const head = {seq: ledger.size, prefixIdentity: ledger.prefixIdentity()};
    const restarted = openJournal(dir, head);
    for (const {view, receipt, cutoff, current, known} of history) {
      const full = partialEvidenceState(counts, observations(restarted, cutoff));
      assert.equal(full.known, known);
      assert.deepEqual(decide(view, receipt, scope.publicKey, full), current);
    }
    const earlier = history[0].cutoff;
    const disk = durable ? durableReplay(root, dir, head,
      {seq: earlier, prefixIdentity: ledger.prefixIdentity(earlier)}, scope.publicKey, history) : {};
    return {mode, targetFailure, correctedCapture: id, journalReplays: history.length, ...disk,
      decisions: history.map(({cutoff, current, known}) => ({cutoff, known, ...current}))};
  } finally {
    rmSync(root, {recursive: true, force: true});
  }
}

if (process.argv[2] === "--recover") {
  console.log(JSON.stringify(recover(process.argv[3], process.argv[4], JSON.parse(readFileSync(0, "utf8")))));
} else {
  const durable = process.argv[2] === "--durable";
  const experiments = [run(0, durable), run(1, durable)];
  assert.deepEqual(experiments.map(item => item.targetFailure), [0, 1]);
  console.log(JSON.stringify({run: durable ? "057" : "053", mask: relation.selected, signedCorrections: 2, signedRetractions: 2,
    verifiedScopeCertificates: 4, replayedDecisions: 10, experiments}, null, 2));
}
