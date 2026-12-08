// M3 fixed witness for recovery of a single verified merge.
import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import {closeSync, fsyncSync, linkSync, lstatSync, mkdtempSync, openSync,
  readFileSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {dirname, join} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {FrozenEvidencePolicy} from "./math-parallel-pilot-v0.7.mjs";
import {fixture} from "./math-parallel-pilot-v0.11.mjs";
import {mergeOnce, revisionPublication} from "./math-parallel-pilot-v0.12.mjs";

const schema = "rtm/merge-publication/1";
const sha256 = bytes => createHash("sha256").update(bytes).digest("hex");

function versions(options) {
  const weights = Buffer.alloc(options.params.length * 8);
  options.params.forEach((value, index) => weights.writeDoubleBE(value, index * 8));
  return {
    weights: sha256(weights),
    policy: sha256(canonical(options.policy.identity)),
    vocabulary: options.vocabRef,
    source: options.descriptorRef,
    implementation: "revision-trial-v0.11/merge-publication-v0.12",
    runtime: {node: process.versions.node, v8: process.versions.v8, arch: process.arch, platform: process.platform},
  };
}

function durableTrial(options) {
  const bank = revisionPublication(options);
  const initialCutoff = options.ledger.size;
  const boundVersions = canonical(versions(options));
  return {
    trial: bank.trial,
    read: bank.read,
    publish(path, left, right) {
      const decision = bank.trial.decision;
      let bytes;
      bank.publish(left, right, publication => {
        bytes = canonical({
          schema, versions: JSON.parse(boundVersions), initialCutoff,
          repairCutoff: decision.repairCutoff, cutoff: publication.cutoff,
          prefixIdentity: options.ledger.prefixIdentity(publication.cutoff),
          parents: publication.parents, state: publication.state, labels: publication.labels,
          proposalIdentity: decision.proposalIdentity, decisionIdentity: sha256(canonical(decision)),
          score: decision.score, protectedEndpointBound: decision.maximumProtectedEndpointBound,
        });
        if (path !== null) storePublication(path, bytes);
      });
      return bytes;
    },
  };
}

function parseRecord(bytes) {
  assert.equal(typeof bytes, "string", "publication must be canonical JSON");
  const record = JSON.parse(bytes);
  assert.equal(record?.schema, schema, "publication schema");
  assert.equal(canonical(record), bytes, "noncanonical publication");
  assert([record.initialCutoff, record.repairCutoff, record.cutoff].every(Number.isSafeInteger)
    && record.initialCutoff > 0 && record.initialCutoff < record.repairCutoff
    && record.repairCutoff < record.cutoff, "publication cutoffs");
  assert(Array.isArray(record.parents) && record.parents.length === 2, "publication parents");
  return record;
}

function recoverPublication(options, bytes) {
  const record = parseRecord(bytes);
  assert(options.policy.boundTo(options.ledger, options.vocabRef), "unbound replay policy");
  assert.equal(canonical(versions(options)), canonical(record.versions), "artifact versions");
  assert.equal(options.ledger.prefixIdentity(record.cutoff), record.prefixIdentity, "ledger prefix");
  const cursor = options.ledger.replayCursor();
  cursor.through(options.policy.declarationCutoff);
  const policy = options.policy.replayAtDeclaration(cursor.ledger);
  cursor.through(record.initialCutoff);
  const rebuilt = durableTrial({...options, ledger: cursor.ledger, policy});
  cursor.through(record.repairCutoff);
  const repaired = rebuilt.trial.repair();
  rebuilt.trial.propose(mergeOnce(repaired.state, ...record.parents));
  cursor.through(record.cutoff);
  rebuilt.trial.evaluate();
  assert.equal(rebuilt.publish(null, ...record.parents), bytes, "publication replay mismatch");
  return {read(ref) {
    cursor.through(options.ledger.size);
    return rebuilt.read(ref);
  }};
}

function storePublication(path, bytes) {
  parseRecord(bytes);
  const parent = dirname(path);
  const draft = mkdtempSync(join(parent, ".rtm-publication-"));
  const file = join(draft, "record");
  try {
    const fd = openSync(file, "wx", 0o600);
    try {
      writeFileSync(fd, bytes, "utf8");
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    try {
      linkSync(file, path);
    } catch (error) {
      if (error.code !== "EEXIST") throw error;
      assert(lstatSync(path).isFile() && readFileSync(path, "utf8") === bytes, "publication conflict");
    }
    const directory = openSync(parent, "r");
    try {
      fsyncSync(directory);
    } finally {
      closeSync(directory);
    }
  } finally {
    rmSync(draft, {recursive: true, force: true});
  }
}

const fixtureOptions = f => ({
  ...f.options, mode: "compress", config: {lambda: .01, retain: .01, minGain: .0001},
});

function staged(reason = "constructed correction") {
  const f = fixture();
  const options = fixtureOptions(f);
  const bank = durableTrial(options);
  f.ledger.correct("s", "a00", "a00r1", "a00r2", 5, {status: "OTHER_ERROR"}, reason);
  const repaired = bank.trial.repair();
  const parents = repaired.state.slots.map(slot => slot.id);
  bank.trial.propose(mergeOnce(repaired.state, ...parents));
  f.labels(["OK", "OTHER_ERROR", "OK"]);
  bank.trial.evaluate();
  return {f, options, bank, parents};
}

function run() {
  const tests = [];
  function test(name, body) { body(); tests.push(name); }
  const directory = mkdtempSync(join(tmpdir(), "rtm-recovery-test-"));
  try {
    const path = join(directory, "published.json");
    const {f, options, bank, parents} = staged();
    const record = bank.publish(path, ...parents);
    const at = f.probe("current", 7, 0, 0), historical = f.Q("historical"), expected = bank.read(at);
    assert(expected);
    test("atomic record can be restored in a separate Node process", () => {
      const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), "--recover-fixture", path],
        {encoding: "utf8"});
      assert.equal(child.status, 0, child.stderr);
      assert.deepEqual(JSON.parse(child.stdout), expected);
    });
    test("retry is idempotent; different records cannot replace the committed file", () => {
      storePublication(path, record);
      const other = canonical({...JSON.parse(record), decisionIdentity: "different"});
      assert.throws(() => storePublication(path, other), /publication conflict/);
      assert.equal(readFileSync(path, "utf8"), record);
    });
    test("a failed store does not activate the merge or allow later backdating", () => {
      const failed = staged();
      const unavailable = join(directory, "missing", "published.json");
      assert.throws(() => failed.bank.publish(unavailable, ...failed.parents), {code: "ENOENT"});
      assert.equal(failed.bank.read(failed.f.probe("current", 7, 0, 0)), null);
      assert.throws(() => failed.bank.publish(path, ...failed.parents), /cutoff changed/);
    });
    test("old availability and predictions survive restoration and subsequent corrections", () => {
      const restored = recoverPublication(options, record);
      assert.equal(restored.read(historical), null);
      assert.deepEqual(restored.read(at), expected);
      f.ledger.correct("s", "a00", "a00r2", "a00r3", 8, {status: "OK"}, "fixture correction");
      assert.deepEqual(restored.read(at), expected);
      assert.deepEqual(recoverPublication(options, record).read(at), expected);
    });
    for (const [capture, oldRevision, newRevision] of [
      ["a00", "a00r2", "a00r3"], ["target-probe", "target-probe-label", "target-probe-label2"],
    ]) {
      test(`correction of ${capture} invalidates future reads across restart`, () => {
        const later = staged();
        const saved = later.bank.publish(join(directory, `${capture}.json`), ...later.parents);
        const laterRestored = recoverPublication(later.options, saved);
        later.f.ledger.correct("s", capture, oldRevision, newRevision, 8,
          {status: "OK"}, "fixture correction");
        const query = later.f.probe("current", 9, 0, 0);
        assert.equal(later.bank.read(query), null);
        assert.equal(laterRestored.read(query), null);
        assert.equal(recoverPublication(later.options, saved).read(query), null);
      });
    }
    test("equal cutoff does not authorize another ledger history", () => {
      const alternate = staged("different correction provenance");
      alternate.f.probe("current", 7, 0, 0);
      assert.equal(alternate.options.ledger.size, JSON.parse(record).cutoff + 1);
      assert.deepEqual(alternate.f.ledger.snapshot(), f.ledger.snapshot(JSON.parse(record).cutoff + 1));
      assert.throws(() => recoverPublication(alternate.options, record), /ledger prefix/);
    });
    test("a different parameter artifact cannot recover the record", () => {
      const params = options.params.slice();
      params[0] += .0125;
      assert.throws(() => recoverPublication({...options, params}, record), /artifact versions/);
    });
    test("a different policy artifact cannot recover the record", () => {
      const cursor = options.ledger.replayCursor();
      cursor.through(options.policy.declarationCutoff);
      const {manifest, declarations} = JSON.parse(options.policy.identity);
      const ref = id => {
        const [namespace, name] = JSON.parse(id);
        return {namespace, id: name};
      };
      const policy = new FrozenEvidencePolicy(cursor.ledger, ref(manifest), options.vocabRef,
        declarations.map(([capture, value]) => ({capture: ref(capture), ...value})), "information");
      cursor.through(options.ledger.size);
      assert.throws(() => recoverPublication({...options, ledger: cursor.ledger, policy}, record),
        /artifact versions/);
    });
    test("replay rejects a changed decision even with the correct prefix", () => {
      const edited = canonical({...JSON.parse(record), decisionIdentity: "different"});
      assert.throws(() => recoverPublication(options, edited), /publication replay mismatch/);
    });
    test("truncated records and unknown formats fail closed", () => {
      assert.throws(() => recoverPublication(options, record.slice(0, -1)), SyntaxError);
      const edited = canonical({...JSON.parse(record), schema: "incompatible"});
      assert.throws(() => recoverPublication(options, edited), /publication schema/);
    });
    test("read-only historical cursors cannot append or rewind", () => {
      const cursor = options.ledger.replayCursor();
      cursor.through(1);
      assert.throws(() => cursor.through(0), /replay cutoff/);
      assert.throws(() => cursor.ledger.policy("r", "late", 5, {allowedOperations: ["convert"]}), /read-only/);
    });
  } finally {
    rmSync(directory, {recursive: true, force: true});
  }
  return {passed: tests.length, tests};
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === "--recover-fixture") {
    const f = fixture();
    f.correct();
    f.labels(["OK", "OTHER_ERROR", "OK"]);
    f.probe("current", 7, 0, 0);
    const saved = readFileSync(process.argv[3], "utf8");
    console.log(JSON.stringify(recoverPublication(fixtureOptions(f), saved).read(f.Q("current"))));
  } else {
    console.log(JSON.stringify(run(), null, 2));
  }
}
