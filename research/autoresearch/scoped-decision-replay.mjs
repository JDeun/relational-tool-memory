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
import {decodeFailure, encodeWord, word16Episode, word32} from "./word-codec-fixtures.mjs";
import {currentScope, issueScope, wordScopeContract} from "./word-scope-proof.mjs";

const training = Array.from({length: 48}, (_, i) => word16Episode("train", i, i % 3));
const relation = fit(training, 64);
const counts = fitSupportCount(relation, training);
const ids = ["a00", "a01"];
const capture = id => canonical(["s", id]);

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
  const p = state.predict(3);
  if (state.known < 2 || p > 0.1 && p < 0.9) return {action: "HOLD", reason: "EVIDENCE", p};
  return {action: p <= 0.1 ? "PROCEED" : "SKIP", reason: "RELATION", p};
}

function run(mode) {
  const dir = mkdtempSync(join(tmpdir(), "rtm-normalized-journal-"));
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

    const restarted = openJournal(dir, {seq: ledger.size, prefixIdentity: ledger.prefixIdentity()});
    for (const {view, receipt, cutoff, current, known} of history) {
      const full = partialEvidenceState(counts, observations(restarted, cutoff));
      assert.equal(full.known, known);
      assert.deepEqual(decide(view, receipt, scope.publicKey, full), current);
    }
    return {mode, targetFailure, correctedCapture: id, journalReplays: history.length,
      decisions: history.map(({cutoff, current, known}) => ({cutoff, known, ...current}))};
  } finally {
    rmSync(dir, {recursive: true, force: true});
  }
}

const experiments = [run(0), run(1)];
assert.deepEqual(experiments.map(item => item.targetFailure), [0, 1]);
console.log(JSON.stringify({run: "053", mask: relation.selected, signedCorrections: 2, signedRetractions: 2,
  verifiedScopeCertificates: 4, replayedDecisions: 10, experiments}, null, 2));
