import assert from "node:assert/strict";
import {generateKeyPairSync, randomUUID} from "node:crypto";
import {mkdtempSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {DatabaseSync} from "node:sqlite";
import {isDeepStrictEqual} from "node:util";
import {restoreProbeBytes} from "./probe-tool-reader.mjs";
import {boundProbeGroup, issueCapturedReadReceipt, issueReadReceipt, verifiedPairXor} from "./read-receipt.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const keys = generateKeyPairSync("ed25519");

function evaluate({family, mask, readerCalls, cases}, root) {
  const path = join(root, `${family}.sqlite`);
  const reader = new DatabaseSync(path);
  const writer = new DatabaseSync(path);
  let reads = 0;
  const counts = {capturedCorrect: 0, legacyReloadWrong: 0, reloadRejected: 0, equalOptionsDifferentCapture: 0,
    tamperedCapture: 0, legacyRejected: 0};
  try {
    writer.exec("CREATE TABLE options (flip INTEGER NOT NULL CHECK (flip IN (0,1))) STRICT");
    writer.exec("INSERT INTO options VALUES (0)");
    const update = writer.prepare("UPDATE options SET flip = ?");
    const get = reader.prepare("SELECT flip FROM options");
    const snapshot = group => Object.freeze({
      worker: group.worker, revision: group.revision, capture: randomUUID(), flip: get.get().flip,
    });
    const preparedRead = (job, options) => {
      const optionsMask = family === "word" ? 2 : 1;
      reads++;
      const value = restoreProbeBytes({...job, flags: job.flags ^ (optionsMask * options.flip)});
      const failed = !isDeepStrictEqual(value, job.expected);
      assert.equal(Number(failed), options.flip ? job.drifted : job.normal);
      return {failed, options, captured: issueCapturedReadReceipt(job, options, failed, keys.privateKey),
        legacy: issueReadReceipt(job, options, failed, keys.privateKey)};
    };
    const run = (group, initial, latch) => {
      assert.equal(update.run(initial).changes, 1);
      const first = snapshot(group);
      const support = preparedRead(group.supports[0], first);
      assert.equal(update.run(initial ^ 1).changes, 1);
      const probe = preparedRead(group.probe, latch ? first : snapshot(group));
      return [support, probe];
    };
    for (const [i, {trace, outcome}] of cases.entries()) {
      for (const [j, probe] of trace.probes.entries()) {
        const fields = {batch: `${family}-batch-${i}`, contract: `${family}/read/v1`};
        const group = {worker: `worker-${i}-${j}`, revision: "settings-1",
          supports: [{...trace.supports[j], ...fields, id: `support-${j}`, role: "support"}],
          probe: {...probe, ...fields, id: `probe-${j}`, role: "probe"}};
        const initial = (i + j) % 2;
        const frozen = run(group, initial, true);
        const reloaded = run(group, initial ^ 1, false);
        const anchored = {...group, capture: frozen[0].options.capture};
        const frozenReceipts = frozen.map(row => row.captured);
        assert.equal(verifiedPairXor(anchored, frozenReceipts, keys.publicKey), outcome);
        counts.capturedCorrect++;

        const legacy = boundProbeGroup(group, reloaded.map(row => row.legacy), keys.publicKey);
        assert(legacy);
        const oldDecision = Number(legacy[0].failed) ^ group.supports[0].normalization ^ Number(legacy[1].failed);
        assert.equal(oldDecision, outcome ^ 1);
        counts.legacyReloadWrong++;
        const reloadAnchor = {...group, capture: reloaded[0].options.capture};
        assert.equal(verifiedPairXor(reloadAnchor, reloaded.map(row => row.captured), keys.publicKey), null);
        counts.reloadRejected++;

        const fromOtherCapture = reloaded[1].captured;
        assert.equal(frozen[0].options.flip, reloaded[1].options.flip);
        assert.equal(frozen[1].failed, reloaded[1].failed);
        assert.equal(verifiedPairXor(anchored, [frozen[0].captured, fromOtherCapture], keys.publicKey), null);
        counts.equalOptionsDifferentCapture++;
        const edited = {...fromOtherCapture, body: {...fromOtherCapture.body, capture: anchored.capture}};
        assert.equal(verifiedPairXor(anchored, [frozen[0].captured, edited], keys.publicKey), null);
        counts.tamperedCapture++;
        assert.equal(verifiedPairXor(anchored, frozen.map(row => row.legacy), keys.publicKey), null);
        counts.legacyRejected++;
      }
    }
    assert.equal(counts.capturedCorrect, 80);
    assert.equal(reads, 320);
    assert.equal(readerCalls + reads, 1048);
    return {family, mask, fixtureReaderCalls: readerCalls, interleavedReaderCalls: reads, ...counts};
  } finally {
    reader.close();
    writer.close();
  }
}

const root = mkdtempSync(join(tmpdir(), "rtm-captured-probes-"));
try {
  const report = {run: "077", families: workerFixtures("worker-probes").map(row => evaluate(row, root))};
  console.log(JSON.stringify(report, null, 2));
} finally {
  rmSync(root, {recursive: true, force: true});
}
