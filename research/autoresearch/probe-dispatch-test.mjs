import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {generateKeyPairSync} from "node:crypto";
import {mkdtempSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {DatabaseSync} from "node:sqlite";
import {fileURLToPath} from "node:url";
import {openProbePublication} from "./probe-publication.mjs";
import {probePlan, probeSchedule} from "./probe-replay-fixtures.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const keys = generateKeyPairSync("ed25519");
const trust = keys.publicKey.export({type: "spki", format: "pem"});
const worker = fileURLToPath(new URL("./probe-restore-worker.mjs", import.meta.url));

function publish(store, family, i, fixture, scenario) {
  const batch = `${family}-${scenario}-${i}`;
  const plan = probePlan(family, i, fixture).map((group, j) => ({
    ...group, ...store.advance(`${batch}-${j}`, group.worker, "profile-a"),
    supports: group.supports.map(job => ({...job, batch})), probe: {...group.probe, batch},
  }));
  const {bytes, flags} = fixture.trace.target;
  const target = {id: "target", slot: plan[0].slot, contract: plan[0].probe.contract, bytes, flags};
  const posted = store.publish(plan, probeSchedule(plan, i, keys.privateKey), target);
  assert.equal(posted.status, "PUBLISHED");
  assert.equal(posted.decision.action, fixture.outcome ? "SKIP" : "PROCEED");
  return {batch, target, plan};
}

function evaluate({family, mask, readerCalls, cases}, directory) {
  const path = join(directory, `${family}.sqlite`);
  const store = openProbePublication(path, keys.publicKey);
  const db = new DatabaseSync(path);
  const recorded = db.prepare("SELECT receipt FROM execution WHERE batch = ?");
  const saved = batch => {
    const row = recorded.get(batch);
    return row ? JSON.parse(row.receipt) : null;
  };
  const counts = {firstCompleted: 0, repeatReturned: 0, skipped: 0, rejectedTarget: 0, rejectedStaleTarget: 0,
    rejectedStaleSupport: 0, recoveredBeforeCommit: 0, recoveredAfterCommit: 0, restoreCalls: 0};
  const run = ({batch, target}, stop) => {
    const child = spawnSync(process.execPath, [worker], {
      input: JSON.stringify({path, batch, target: {...target, bytes: target.bytes.toString("hex")}, trust, stop}),
      encoding: "utf8",
    });
    if (child.error) throw child.error;
    const calls = child.stderr.split("\n").filter(line => line === "RTM_RESTORE_ATTEMPT").length;
    counts.restoreCalls += calls;
    if (stop) {
      assert.equal(child.status, stop === "before-commit" ? 73 : 74, child.stderr);
      assert.equal(child.stdout, "");
      assert.equal(calls, 1);
      return null;
    }
    assert.equal(child.status, 0, child.stderr);
    const result = JSON.parse(child.stdout);
    assert.equal(calls, result.status === "EXECUTED" ? 1 : 0);
    return result;
  };
  try {
    for (const [i, fixture] of cases.entries()) {
      const clean = publish(store, family, i, fixture, "clean");
      if (fixture.outcome) {
        assert.deepEqual(run(clean), {status: "HOLD", reason: "NOT_PROCEED"});
        assert.equal(saved(clean.batch), null);
        counts.skipped++;
        continue;
      }
      const want = fixture.trace.target.expected;
      const done = run(clean);
      assert.equal(done.status, "EXECUTED");
      assert.deepEqual(done.receipt.output, want);
      assert.deepEqual(saved(clean.batch), done.receipt);
      counts.firstCompleted++;
      assert.deepEqual(run(clean), {status: "EXISTING", receipt: done.receipt});
      counts.repeatReturned++;

      for (const changed of [{bytes: Buffer.concat([clean.target.bytes, Buffer.of(0)])}, {flags: clean.target.flags ^ 1}]) {
        assert.deepEqual(run({...clean, target: {...clean.target, ...changed}}), {status: "HOLD", reason: "TARGET"});
        counts.rejectedTarget++;
      }
      for (const [iSlot, kind] of ["rejectedStaleTarget", "rejectedStaleSupport"].entries()) {
        const stale = publish(store, family, i, fixture, kind);
        const {slot, worker: workerId} = stale.plan[iSlot];
        store.advance(slot, workerId, "profile-b");
        assert.deepEqual(run(stale), {status: "HOLD", reason: "STALE"});
        assert.equal(saved(stale.batch), null);
        counts[kind]++;
      }

      const pending = publish(store, family, i, fixture, "before");
      run(pending, "before-commit");
      assert.equal(saved(pending.batch), null);
      const recovered = run(pending);
      assert.equal(recovered.status, "EXECUTED");
      assert.deepEqual(recovered.receipt.output, want);
      assert.deepEqual(saved(pending.batch), recovered.receipt);
      counts.recoveredBeforeCommit++;

      const completed = publish(store, family, i, fixture, "after");
      run(completed, "after-commit");
      const receipt = saved(completed.batch);
      assert.deepEqual(receipt.output, want);
      const invalidated = completed.plan[0];
      store.advance(invalidated.slot, invalidated.worker, "profile-b");
      assert.deepEqual(run(completed), {status: "EXISTING", receipt});
      counts.recoveredAfterCommit++;
    }
    const executions = db.prepare("SELECT COUNT(*) AS n FROM execution").get().n;
    assert.equal(executions, 24);
    assert.equal(counts.restoreCalls, 32);
    return {family, mask, readerCalls, targetResults: executions, ...counts};
  } finally {
    db.close();
    store.close();
  }
}

const directory = mkdtempSync(join(tmpdir(), "rtm-probe-dispatch-"));
try {
  const report = {run: "075", callsPerQuery: 11, families: workerFixtures("worker-probes").map(row => evaluate(row, directory))};
  console.log(JSON.stringify(report, null, 2));
} finally {
  rmSync(directory, {recursive: true, force: true});
}
