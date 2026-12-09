import assert from "node:assert/strict";
import {generateKeyPairSync} from "node:crypto";
import {mkdtempSync, readFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {DatabaseSync} from "node:sqlite";
import {isDeepStrictEqual} from "node:util";
import {restoreProbeBytes} from "./probe-tool-reader.mjs";
import {issueCapturedReadReceipt, issueReadReceipt} from "./read-receipt.mjs";
import {openReliabilityPublication} from "./reliability-publication.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const keys = generateKeyPairSync("ed25519");
const archived = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-082.json", import.meta.url), "utf8"));
const {fitted_pair: pairRates, fitted_last: lastRate} = archived;
const kinds = [0, 0, 1, 1, 1];

function reference(codes, last, reversed) {
  let odds = last ? (1 - lastRate) / lastRate : lastRate / (1 - lastRate);
  for (const [i, code] of codes.entries()) {
    const law = pairRates[kinds[i] ^ Number(reversed)];
    odds *= law[code ^ 2] / law[code];
  }
  return odds / (1 + odds);
}

function tally(counts, decision, outcome) {
  if (decision.action === "HOLD") return;
  counts.accepted++;
  if ((decision.action === "SKIP" ? 1 : 0) !== outcome) counts.wrong++;
}

function evaluate({family, readerCalls, cases}, root, evidenceRows) {
  const path = join(root, `${family}.sqlite`);
  const open = () => openReliabilityPublication(path, keys.publicKey, {pairRates, lastRate});
  const publication = open();
  const editor = open();
  const audit = new DatabaseSync(path);
  const records = audit.prepare("SELECT count(*) AS n FROM reliability_publication");
  const optionsMask = family === "word" ? 2 : 1;
  const contract = `${family}/read/v1`;
  const [last, ...pairs] = ["last", ...kinds].map((kind, slot) => ({worker: `worker-${slot}`, revision: "settings-1", kind}));
  const current = {contract, last, pairs};
  const initial = {...current, pairs: pairs.map(pair => ({...pair, kind: pair.kind ^ 1}))};
  const counts = {family, fixtureReads: readerCalls, physicalReads: 0, blockedStale: 0, hiddenHistorical: 0,
    changedDecision: 0, sameEvidence: 0, idempotent: 0, mismatchedProofs: 0, blockedReversion: 0,
    staleComparator: {accepted: 0, wrong: 0}, corrected: {accepted: 0, wrong: 0}};
  let final;
  try {
    for (const [i, {trace, outcome}] of cases.entries()) {
      const batch = `${family}-${i}`;
      const read = (fixture, worker, role, id, flip) => {
        const {bytes, flags, normalization} = fixture;
        const request = {batch, contract, id, role, bytes, flags, ...(role === "support" ? {normalization} : {})};
        const restored = restoreProbeBytes({...request, flags: flags ^ (optionsMask * flip)});
        const failed = !isDeepStrictEqual(restored, fixture.expected);
        assert.equal(Number(failed), flip ? fixture.drifted : fixture.normal);
        counts.physicalReads++;
        const receipt = worker.capture ? issueCapturedReadReceipt(request, worker, failed, keys.privateKey) :
          issueReadReceipt(request, worker, failed, keys.privateKey);
        return {request, receipt, failed};
      };
      const mixed = Math.floor(i / 2) % 2;
      const codes = [];
      const groups = pairs.map(({worker, revision}, j) => {
        const capture = `${batch}-capture-${j}`;
        const state = {worker, revision, capture};
        const shared = (i + j) % 2;
        const support = read(trace.supports[j], state, "support", `support-${j}`, shared ^ (mixed & kinds[j]));
        const probe = read(trace.probes[j], state, "probe", `probe-${j}`, shared);
        const vote = Number(support.failed) ^ support.request.normalization ^ Number(probe.failed);
        assert.equal(vote, outcome ^ (mixed & kinds[j]));
        codes.push(2 * vote + Number(probe.failed));
        return {...state, supports: [support.request], probe: probe.request, receipts: [support.receipt, probe.receipt]};
      });
      const singleton = read(trace.supports[5], last, "support", "unpaired", Math.floor(i / 4) % 2);
      const lastBit = Number(singleton.failed) ^ singleton.request.normalization;
      const plan = {batch, groups, last: {...last, request: singleton.request, receipt: singleton.receipt}};

      const oldGeneration = editor.revise(initial);
      const old = publication.publish(plan, oldGeneration);
      assert(Math.abs(old.decision.failProbability - reference(codes, lastBit, true)) <= 1e-12);
      tally(counts.staleComparator, old.decision, outcome);
      if (old.status === "PUBLISHED") assert.deepEqual(publication.current(batch)?.decision, old.decision);

      const generation = editor.revise(current);
      const oldRows = records.get().n;
      assert.deepEqual(publication.publish(plan, oldGeneration), {status: "HOLD", reason: "STALE_RELATION"});
      assert.equal(records.get().n, oldRows);
      counts.blockedStale++;
      assert.equal(publication.current(batch), null);
      if (old.status === "PUBLISHED") {
        assert.deepEqual(publication.historical(batch, oldGeneration).decision, old.decision);
        counts.hiddenHistorical++;
      }
      const fresh = publication.publish(plan, generation);
      assert(Math.abs(fresh.decision.failProbability - reference(codes, lastBit, false)) <= 1e-12);
      if (evidenceRows) evidenceRows.push({family, batch, outcome, previous: old.observed, corrected: fresh.observed});
      tally(counts.corrected, fresh.decision, outcome);
      counts.changedDecision += Number(old.decision.action !== fresh.decision.action);
      counts.sameEvidence++;
      const committed = records.get().n;
      const repeated = publication.publish(plan, generation);
      assert.deepEqual(repeated, fresh.status === "PUBLISHED" ? {...fresh, status: "EXISTING"} : fresh);
      assert.equal(records.get().n, committed);
      counts.idempotent++;

      const [first, ...rest] = groups;
      for (const variant of [{capture: `${first.capture}-other`}, {revision: "settings-2"}]) {
        const wrong = {...first, ...variant};
        assert.deepEqual(publication.publish({...plan, groups: [wrong, ...rest]}, generation), {status: "HOLD", reason: "PROOF"});
        counts.mismatchedProofs++;
      }
      assert.equal(records.get().n, committed);
      if (fresh.status === "PUBLISHED") final = {batch, generation, oldGeneration, decision: fresh.decision, plan};
    }

    assert(final);
    const reverted = editor.revise(initial);
    assert(reverted > final.generation);
    assert.deepEqual(publication.publish(final.plan, final.oldGeneration), {status: "HOLD", reason: "STALE_RELATION"});
    assert.equal(publication.current(final.batch), null);
    counts.blockedReversion++;
    const settingsChanged = editor.revise({...current, pairs: [{...pairs[0], revision: "settings-2"}, ...pairs.slice(1)]});
    assert.deepEqual(publication.publish(final.plan, settingsChanged), {status: "HOLD", reason: "PROOF"});
    counts.mismatchedProofs++;
    const reopened = open();
    try {
      assert.deepEqual(reopened.historical(final.batch, final.generation).decision, final.decision);
      assert.equal(reopened.current(final.batch), null);
    } finally {
      reopened.close();
    }
    assert(counts.changedDecision >= 1);
    assert.equal(counts.blockedStale, 16);
    assert.equal(counts.hiddenHistorical, counts.staleComparator.accepted);
    assert.equal(counts.physicalReads, 176);
    return counts;
  } finally {
    audit.close();
    editor.close();
    publication.close();
  }
}

const started = performance.now();
assert(process.argv.length === 2 || (process.argv.length === 3 && process.argv[2] === "--evidence"));
const evidenceRows = process.argv[2] === "--evidence" ? [] : null;
const root = mkdtempSync(join(tmpdir(), "rtm-attested-reliability-"));
try {
  const report = {run: "083", families: workerFixtures("worker-probes").map(row => evaluate(row, root, evidenceRows))};
  assert(performance.now() - started <= 120_000);
  console.log(JSON.stringify(evidenceRows ? {report, evidence: evidenceRows} : report, null, 2));
} finally {
  rmSync(root, {recursive: true, force: true});
}
