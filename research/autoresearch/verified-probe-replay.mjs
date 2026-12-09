import assert from "node:assert/strict";
import {generateKeyPairSync} from "node:crypto";
import {groupWithProbeLikelihood} from "./calibration-likelihood.mjs";
import {boundProbeGroup, boundRead, issueReadReceipt} from "./read-receipt.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const supportCounts = [2, 1, 1, 1, 1];
const setting = 3 / 8;
const local = 1 / 16;
const trust = generateKeyPairSync("ed25519");
const otherKey = generateKeyPairSync("ed25519").privateKey;
const hold = {action: "HOLD", failProbability: null};

function plan(family, i, {trace}) {
  const batch = `${family}-batch-${i}`;
  const contract = `${family}/read/v1`;
  const job = (role, id, captured) => ({role, id, batch, contract, ...captured});
  let offset = 0;
  return supportCounts.map((size, j) => {
    const supports = trace.supports.slice(offset, offset + size).map((row, k) => job("support", `s-${j}-${k}`, row));
    offset += size;
    return {worker: `worker-${j}-incarnation-1`, revision: "settings-1", supports,
      probe: job("probe", `p-${j}`, trace.probes[j])};
  });
}

function replay(plan, envelopes, strict = true) {
  const workers = plan.map(group => JSON.stringify([group.worker, group.revision]));
  const jobIds = plan.flatMap(({supports, probe}) => [...supports, probe].map(job => job.id));
  if (envelopes.length !== plan.length || new Set(jobIds).size !== jobIds.length ||
    (strict && new Set(workers).size !== workers.length)) return hold;
  let zero = 0.5, one = 0.5;
  for (const [i, group] of plan.entries()) {
    const jobs = [...group.supports, group.probe];
    const proof = envelopes[i];
    if (proof?.length !== jobs.length) return hold;
    const verified = strict ? boundProbeGroup(group, proof, trust.publicKey) :
      jobs.map((job, j) => boundRead(job, proof[j], trust.publicKey));
    if (!verified?.every(Boolean)) return hold;
    const failed = group.supports.reduce((sum, job, j) => sum + (Number(verified[j].failed) ^ job.normalization), 0);
    const probe = Number(verified.at(-1).failed);
    zero *= groupWithProbeLikelihood(group.supports.length, failed, probe, setting, local);
    one *= groupWithProbeLikelihood(group.supports.length, group.supports.length - failed, probe, setting, local);
  }
  const failProbability = one / (zero + one);
  const action = failProbability <= 0.1 ? "PROCEED" : failProbability >= 0.9 ? "SKIP" : "HOLD";
  return {action, failProbability};
}

const signed = (job, state, drift, key = trust.privateKey) =>
  issueReadReceipt(job, state, Boolean(drift ? job.drifted : job.normal), key);
const schedule = (plan, i) => plan.map((group, j) =>
  [...group.supports, group.probe].map(job => signed(job, group, (i + j) % 2)));

function replaceProbes(plan, proofs, i, change) {
  return proofs.map((envelopes, j) =>
    [...envelopes.slice(0, -1), signed(plan[j].probe, change(plan[j]), 1 - ((i + j) % 2))]);
}

function replaceFirst(proofs, first) {
  return [[first, ...proofs[0].slice(1)], ...proofs.slice(1)];
}

function evaluate({family, mask, readerCalls, cases}) {
  const detached = {worker: {baselineWrong: 0, candidateHeld: 0}, revision: {baselineWrong: 0, candidateHeld: 0}};
  const rejected = {};
  let verified = 0, serialized = 0, refreshed = 0;
  for (const [i, row] of cases.entries()) {
    const planned = plan(family, i, row);
    const expected = row.outcome ? "SKIP" : "PROCEED";
    const opposite = row.outcome ? "PROCEED" : "SKIP";
    const issued = schedule(planned, i);
    const valid = replay(planned, issued);
    assert.equal(valid.action, expected);
    verified++;
    assert.deepEqual(replay(planned, JSON.parse(JSON.stringify(issued))), valid);
    serialized++;
    const changes = {
      worker: group => ({...group, worker: `${group.worker}-replacement`}),
      revision: group => ({...group, revision: "settings-2"}),
    };
    for (const [axis, change] of Object.entries(changes)) {
      const mismatched = replaceProbes(planned, issued, i, change);
      assert.equal(replay(planned, mismatched, false).action, opposite);
      detached[axis].baselineWrong++;
      assert.deepEqual(replay(planned, mismatched), hold);
      detached[axis].candidateHeld++;
    }

    const first = planned[0].supports[0];
    const group = planned[0];
    const firstReceipt = issued[0][0];
    const stalePlan = planned.map(changes.revision);
    const foreignBatch = planned.map(({supports, probe, ...state}) => ({
      ...state, supports: supports.map(job => ({...job, batch: `${job.batch}-next`})),
      probe: {...probe, batch: `${probe.batch}-next`},
    }));
    const misplaced = {
      oldBatch: replay(foreignBatch, issued),
      oldConfiguration: replay(stalePlan, issued),
      corruptResult: replay(planned, replaceFirst(issued, {...firstReceipt, body: {
        ...firstReceipt.body, failed: !firstReceipt.body.failed,
      }})),
      wrongBytes: replay(planned, replaceFirst(issued, signed({...first, bytes: Buffer.concat([first.bytes, Buffer.of(0)])}, group, i % 2))),
      wrongFlags: replay(planned, replaceFirst(issued, signed({...first, flags: first.flags ^ 1}, group, i % 2))),
      wrongContract: replay(planned, replaceFirst(issued, signed({...first, contract: "different/read/v1"}, group, i % 2))),
      wrongRole: replay(planned, replaceFirst(issued, signed({...first, role: "probe"}, group, i % 2))),
      otherSigner: replay(planned, replaceFirst(issued, signed(first, group, i % 2, otherKey))),
      duplicateJob: replay(planned, replaceFirst(issued, issued[0][1])),
      missingProbe: replay(planned, [issued[0].slice(0, -1), ...issued.slice(1)]),
      duplicateSetting: replay([group, {...planned[1], worker: group.worker}, ...planned.slice(2)],
        [issued[0], [...planned[1].supports, planned[1].probe].map(job => signed(job, group, (i + 1) % 2)), ...issued.slice(2)]),
    };
    for (const [name, decision] of Object.entries(misplaced)) {
      assert.deepEqual(decision, hold, name);
      rejected[name] = (rejected[name] ?? 0) + 1;
    }
    assert.equal(replay(stalePlan, schedule(stalePlan, i + 1)).action, expected);
    refreshed++;
  }
  return {family, mask, readerCalls, verified, serialized, refreshed, detached, rejected};
}

const report = {run: "073", setting, local, queriesPerFamily: 16, callsPerQuery: 11,
  families: workerFixtures("worker-probes").map(evaluate)};
console.log(JSON.stringify(report, null, 2));
