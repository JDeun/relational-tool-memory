// M3 trusted local journal and one-use holdout receipt.
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {installRecord} from "./immutable-record.mjs";
import {MathLedger} from "./math-admission-v0.2.mjs";
import {FrozenEvidencePolicy} from "./math-parallel-pilot-v0.7.mjs";
import {fixture} from "./math-parallel-pilot-v0.11.mjs";
import {mergeOnce} from "./math-parallel-pilot-v0.12.mjs";
import {durableTrial, recoverPublication} from "./math-parallel-pilot-v0.13.mjs";
import {sealEvaluation} from "./math-parallel-pilot-v0.14.mjs";

const commandLengths = new Map([
  ["descriptor", 4], ["policy", 4], ["prior", 4], ["manifest", 4], ["capture", 4],
  ["vocabulary", 4], ["observe", 5], ["correct", 7], ["retract", 5],
]);
const sourceSchema = "rtm/source-event/1";

function openJournal(directory, expectedHead) {
  const entries = readdirSync(directory, {withFileTypes: true})
    .filter(entry => !(entry.isDirectory() && entry.name.startsWith(".rtm-record-")));
  assert(entries.every(entry => entry.isFile() && /^[1-9]\d*\.json$/.test(entry.name)), "invalid journal entry");
  const seq = entry => Number(entry.name.slice(0, -5));
  entries.sort((a, b) => seq(a) - seq(b));
  let replaying = null;
  const ledger = new MathLedger(event => {
    const bytes = canonical({schema: sourceSchema, ...event});
    if (replaying === null) {
      installRecord(join(directory, `${event.seq}.json`), bytes);
    } else {
      assert.equal(bytes, replaying, "event replay mismatch");
    }
  });
  for (const entry of entries) {
    const next = ledger.size + 1;
    assert.equal(seq(entry), next, "noncontiguous journal");
    replaying = readFileSync(join(directory, entry.name), "utf8");
    const record = JSON.parse(replaying);
    assert(record?.schema === sourceSchema && record.seq === next, "event record schema or sequence");
    assert(commandLengths.has(record.command) && Array.isArray(record.args)
      && record.args.length === commandLengths.get(record.command), "unsupported journal command");
    assert.equal(ledger[record.command](...record.args), next, "event replay did not append");
    assert.equal(ledger.size, next, "event replay returned an existing receipt");
  }
  replaying = null;
  if (expectedHead) {
    assert.deepEqual({seq: ledger.size, prefixIdentity: ledger.prefixIdentity()}, expectedHead,
      "journal head differs from trusted checkpoint");
  }
  return ledger;
}

function evaluateHoldout(directory, holdoutId, evaluation, reveal) {
  assert(typeof holdoutId === "string" && holdoutId.length > 0 && holdoutId.trim() === holdoutId,
    "stable holdout identity");
  assert(typeof reveal === "function", "label reveal");
  const key = createHash("sha256").update(canonical(holdoutId)).digest("hex");
  const opened = join(directory, `${key}.opened.json`);
  const result = join(directory, `${key}.result.json`);
  const receipt = {schema: "rtm/holdout-opened/1", holdoutId, binding: evaluation.binding};
  assert(installRecord(opened, canonical(receipt)), "holdout already opened");
  const evaluated = evaluation.evaluate(reveal());
  assert.equal(evaluated.binding, receipt.binding);
  installRecord(result, canonical(evaluated));
  return evaluated;
}

function holdout(alpha = .05) {
  const baseline = [.2, .2, .2, .2, .2];
  return sealEvaluation({searchGroups: ["search"], holdoutGroups: [{id: "heldout", queries: [{id: "q", baseline}]}],
    candidates: [{id: "unchanged", forecasts: [{id: "q", p: baseline}]}], alpha, minGain: .01});
}

function run() {
  const root = mkdtempSync(join(tmpdir(), "rtm-journal-pilot-"));
  const tests = [];
  function test(name, fn) { fn(); tests.push(name); }
  const newDirectory = name => { const p = join(root, name); mkdirSync(p); return p; };
  try {
    const source = newDirectory("source");
    const f = fixture(openJournal(source));
    const {ledger, policy, ...reference} = f.options;
    const artifacts = {...reference, mode: "compress", config: {lambda: .01, retain: .01, minGain: .0001}};
    const bindings = join(root, "bindings.json");
    installRecord(bindings, canonical({policyIdentity: policy.identity, ...artifacts}));
    const trial = durableTrial({ledger, policy, ...artifacts});
    f.correct();
    const repaired = trial.trial.repair();
    const parents = repaired.state.slots.map(slot => slot.id);
    trial.trial.propose(mergeOnce(repaired.state, ...parents));
    f.labels(["OK", "OTHER_ERROR", "OK"]);
    trial.trial.evaluate();
    const publication = join(root, "merge.json");
    trial.publish(publication, ...parents);
    const historical = f.Q("historical"), current = f.probe("current", 7, 0, 0);
    const expected = trial.read(current);
    assert(expected);
    const head = {seq: ledger.size, prefixIdentity: ledger.prefixIdentity()};
    test("journal restores events, historical views and idempotent receipts", () => {
      const restored = openJournal(source, head);
      assert.deepEqual(restored.snapshot(), ledger.snapshot());
      assert.deepEqual(restored.view(historical), ledger.view(historical));
      const policySequence = ledger.snapshot().archive.find(event => event.registryKind === "policy").availableSeq;
      assert.equal(restored.policy("r", "policy", 0, {allowedOperations: ["convert", "translate"]}), policySequence);
      assert.throws(() => restored.policy("r", "policy", 0, {allowedOperations: ["convert"]}), /receipt conflict/);
      assert.equal(restored.size, head.seq);
    });
    test("full source rehydration reproduces durable predictions across corrections", () => {
      const restored = openJournal(source, head);
      const {policyIdentity: identity, ...versions} = JSON.parse(readFileSync(bindings, "utf8"));
      const policy = FrozenEvidencePolicy.recover(restored, identity);
      const options = {ledger: restored, policy, ...versions};
      const saved = readFileSync(publication, "utf8");
      const recovered = recoverPublication(options, saved);
      assert.equal(recovered.read(historical), null);
      assert.deepEqual(recovered.read(current), expected);
      restored.correct("s", "a00", "a00r2", "a00r3", 8, {status: "OK"}, "after restart");
      assert.deepEqual(recovered.read(current), expected);
      const advanced = openJournal(source, {seq: restored.size, prefixIdentity: restored.prefixIdentity()});
      const reopened = {...options, ledger: advanced, policy: FrozenEvidencePolicy.recover(advanced, identity)};
      assert.deepEqual(recoverPublication(reopened, saved).read(current), expected);
      advanced.retract("s", "a00", "a00r3", 9, "after restart withdrawal");
      assert.deepEqual(openJournal(source).snapshot(), advanced.snapshot());
    });
    test("source append failure preserves the previous in-memory and replayed head", () => {
      const missing = join(root, "missing");
      const pending = new MathLedger(record => installRecord(join(missing, `${record.seq}.json`), canonical(record)));
      assert.throws(() => pending.policy("r", "policy", 0, {allowedOperations: ["convert"]}), {code: "ENOENT"});
      assert.equal(pending.size, 0);
      assert.deepEqual(pending.snapshot().active, []);
      mkdirSync(missing);
      assert.equal(openJournal(missing).size, 0);
    });
    test("journal rejects gaps, tampering, unsupported commands and tail rollback", () => {
      const scratch = newDirectory("scratch");
      const first = readFileSync(join(source, "1.json"), "utf8");
      writeFileSync(join(scratch, "2.json"), first);
      assert.throws(() => openJournal(scratch), /noncontiguous journal/);
      rmSync(join(scratch, "2.json"));
      const path = join(scratch, "1.json");
      writeFileSync(path, canonical({...JSON.parse(first), prefixIdentity: "changed"}));
      assert.throws(() => openJournal(scratch), /event replay mismatch/);
      writeFileSync(path, canonical({...JSON.parse(first), command: "snapshot"}));
      assert.throws(() => openJournal(scratch), /unsupported journal command/);
      writeFileSync(path, first);
      mkdirSync(join(scratch, ".rtm-record-abandoned"));
      assert.equal(openJournal(scratch).size, 1);
      assert.throws(() => openJournal(scratch, head), /trusted checkpoint/);
    });
    test("holdout result is persisted and the same dataset cannot be reopened", () => {
      const receipts = newDirectory("receipts");
      const id = "heldout-release-001";
      const evaluation = evaluateHoldout(receipts, id, holdout(), () => [{id: "q", y: 0}]);
      assert.equal(evaluation.selected, null);
      const result = readdirSync(receipts).find(name => name.endsWith(".result.json"));
      assert.equal(readFileSync(join(receipts, result), "utf8"), canonical(evaluation));
      const noRead = () => assert.fail("second label read");
      assert.throws(() => evaluateHoldout(receipts, id, holdout(), noRead), /already opened/);
      assert.throws(() => evaluateHoldout(receipts, id, holdout(.01), noRead), /record conflict/);
    });
    test("an interrupted revelation consumes the holdout without publishing a result", () => {
      const receipts = newDirectory("interruption");
      const id = "heldout-release-002";
      assert.throws(() => evaluateHoldout(receipts, id, holdout(), () => {
        throw Error("interrupted");
      }), /interrupted/);
      assert(readdirSync(receipts).every(name => name.endsWith(".opened.json")));
      assert.throws(() => evaluateHoldout(receipts, id, holdout(), () => assert.fail("second label read")),
        /already opened/);
    });
  } finally {
    rmSync(root, {recursive: true, force: true});
  }
  return {passed: tests.length, tests};
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(run(), null, 2));
}

export {openJournal, evaluateHoldout};
