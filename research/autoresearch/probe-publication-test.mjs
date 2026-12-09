import assert from "node:assert/strict";
import {generateKeyPairSync} from "node:crypto";
import {mkdtempSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {DatabaseSync} from "node:sqlite";
import {verifiedProbeDecision} from "./probe-decision.mjs";
import {openProbePublication} from "./probe-publication.mjs";
import {probePlan, probeSchedule} from "./probe-replay-fixtures.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const trust = generateKeyPairSync("ed25519");
const stale = {status: "HOLD", reason: "STALE"};
const batchOf = plan => plan[0].probe.batch;

function scenario(store, family, i, fixture, name) {
  return probePlan(`${family}-${name}`, i, fixture).map((group, j) => ({
    ...group, ...store.advance(`${family}-${name}-${i}-${j}`, group.worker, "profile-a"),
  }));
}

function expected(fixture, result) {
  assert.equal(result.status, "PUBLISHED");
  assert.equal(result.decision.action, fixture.outcome ? "SKIP" : "PROCEED");
}

function recoverPlan({groups}) {
  const restore = job => ({...job, bytes: Buffer.from(job.bytes, "hex")});
  return groups.map(({supports, probe, ...state}) => ({...state, supports: supports.map(restore), probe: restore(probe)}));
}

function evaluate({family, mask, readerCalls, cases}, directory) {
  const path = join(directory, `${family}.sqlite`);
  const store = openProbePublication(path, trust.publicKey);
  const updater = openProbePublication(path, trust.publicKey);
  const otherConnection = new DatabaseSync(path);
  const oldRecords = [];
  const counts = {published: 0, idempotent: 0, conflict: 0, staleBeforePublication: 0, aba: 0, refreshed: 0,
    unrelated: 0, recovered: 0, invalidatedAfterPublication: 0, writerLocked: 0};
  try {
    const unrelated = updater.advance(`${family}-unrelated`, "spare-worker", "profile-a");
    otherConnection.exec("BEGIN IMMEDIATE");
    try {
      assert.throws(() => updater.advance(unrelated.slot, unrelated.worker, "profile-b"), /locked/i);
      counts.writerLocked++;
    } finally {
      otherConnection.exec("ROLLBACK");
    }
    assert.deepEqual(store.state(unrelated.slot), unrelated);

    for (const [i, fixture] of cases.entries()) {
      const clean = scenario(store, family, i, fixture, "clean");
      const receipts = probeSchedule(clean, i, trust.privateKey);
      const published = store.publish(clean, receipts);
      expected(fixture, published);
      counts.published++;
      assert.deepEqual(store.publish(clean, JSON.parse(JSON.stringify(receipts))), {
        status: "EXISTING", decision: published.decision,
      });
      counts.idempotent++;
      assert.deepEqual(store.publish(clean, probeSchedule(clean, i + 1, trust.privateKey)), {
        status: "HOLD", reason: "CONFLICT",
      });
      counts.conflict++;
      oldRecords.push(store.historical(batchOf(clean)));

      const pending = scenario(store, family, i, fixture, "pending");
      const staleProofs = probeSchedule(pending, i, trust.privateKey);
      const prepared = verifiedProbeDecision(pending, staleProofs, trust.publicKey);
      assert.equal(prepared.action, published.decision.action);
      const change = updater.advance(pending[0].slot, `${pending[0].worker}-replacement`, "profile-b");
      assert.deepEqual(verifiedProbeDecision(pending, staleProofs, trust.publicKey), prepared);
      assert.deepEqual(store.publish(pending, staleProofs), stale);
      assert.equal(store.historical(batchOf(pending)), null);
      counts.staleBeforePublication++;
      const newReadSet = [{...pending[0], ...change}, ...pending.slice(1)];
      expected(fixture, store.publish(newReadSet, probeSchedule(newReadSet, i + 1, trust.privateKey)));
      counts.refreshed++;

      const aba = scenario(store, family, i, fixture, "aba");
      const abaProofs = probeSchedule(aba, i, trust.privateKey);
      updater.advance(aba[0].slot, aba[0].worker, "profile-b");
      const back = updater.advance(aba[0].slot, aba[0].worker, aba[0].profile);
      assert.equal(back.profile, aba[0].profile);
      assert.notEqual(back.revision, aba[0].revision);
      assert.deepEqual(store.publish(aba, abaProofs), stale);
      assert.equal(store.historical(batchOf(aba)), null);
      counts.aba++;

      const apart = scenario(store, family, i, fixture, "apart");
      const apartProofs = probeSchedule(apart, i, trust.privateKey);
      updater.advance(unrelated.slot, unrelated.worker, "profile-next");
      expected(fixture, store.publish(apart, apartProofs));
      counts.unrelated++;
    }
  } finally {
    otherConnection.close();
    updater.close();
    store.close();
  }

  const recovered = openProbePublication(path, trust.publicKey);
  try {
    for (const record of oldRecords) {
      assert(record);
      assert.deepEqual(recovered.current(record.batch), record);
      assert.deepEqual(verifiedProbeDecision(recoverPlan(record), record.receipts, trust.publicKey), record.decision);
      counts.recovered++;
      recovered.advance(record.groups[0].slot, record.groups[0].worker, "profile-b");
      assert.equal(recovered.current(record.batch), null);
      assert.deepEqual(recovered.historical(record.batch), record);
      counts.invalidatedAfterPublication++;
    }
  } finally {
    recovered.close();
  }
  return {family, mask, readerCalls, ...counts};
}

const directory = mkdtempSync(join(tmpdir(), "rtm-probe-publish-"));
try {
  const report = {run: "074", callsPerQuery: 11, families: workerFixtures("worker-probes").map(row => evaluate(row, directory))};
  console.log(JSON.stringify(report, null, 2));
} finally {
  rmSync(directory, {recursive: true, force: true});
}
