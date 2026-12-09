import assert from "node:assert/strict";
import {DatabaseSync} from "node:sqlite";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {probePolicy, verifiedProbeDecision} from "./probe-decision.mjs";

export function transaction(db, write, run) {
  db.exec(write ? "BEGIN IMMEDIATE" : "BEGIN");
  try {
    const value = run();
    db.exec("COMMIT");
    return value;
  } catch (error) {
    db.exec("ROLLBACK");
    throw error;
  }
}

function recordedRequest({id, role, batch, contract, bytes, flags, normalization}) {
  return {id, role, batch, contract, bytes: bytes.toString("hex"), flags, normalization: normalization ?? null};
}

function targetBinding(target) {
  const {slot, id, contract, bytes, flags} = target ?? {};
  if (![slot, id, contract].every(x => typeof x === "string" && x.length > 0) ||
    !Buffer.isBuffer(bytes) || !bytes.length || !Number.isSafeInteger(flags) || flags < 0 || flags > 3) return null;
  return {slot, id, contract, bytes: bytes.toString("hex"), flags};
}

export function openProbePublication(path, trustKey) {
  const db = new DatabaseSync(path);
  db.exec(`
    CREATE TABLE IF NOT EXISTS worker_state (
      slot TEXT PRIMARY KEY,
      worker TEXT NOT NULL,
      profile TEXT NOT NULL,
      generation INTEGER NOT NULL CHECK (generation BETWEEN 1 AND 9007199254740991)
    ) STRICT;
    CREATE TABLE IF NOT EXISTS decision (
      batch TEXT PRIMARY KEY,
      record TEXT NOT NULL
    ) STRICT;
    CREATE TABLE IF NOT EXISTS execution (
      batch TEXT PRIMARY KEY REFERENCES decision(batch),
      receipt TEXT NOT NULL
    ) STRICT;
  `);
  const selectState = db.prepare("SELECT * FROM worker_state WHERE slot = ?");
  const selectDecision = db.prepare("SELECT record FROM decision WHERE batch = ?");
  const insertDecision = db.prepare("INSERT INTO decision (batch, record) VALUES (?, ?)");
  const selectExecution = db.prepare("SELECT receipt FROM execution WHERE batch = ?");
  const insertExecution = db.prepare("INSERT INTO execution (batch, receipt) VALUES (?, ?)");
  const changeState = db.prepare(`
    INSERT INTO worker_state (slot, worker, profile, generation) VALUES (?, ?, ?, 1)
    ON CONFLICT(slot) DO UPDATE SET worker = excluded.worker, profile = excluded.profile, generation = generation + 1
    RETURNING *
  `);
  const fromRow = ({slot, worker, profile, generation}) => ({slot, worker, profile, revision: `settings-${generation}`});
  const historical = batch => {
    const found = selectDecision.get(batch);
    return found ? JSON.parse(found.record) : null;
  };
  const current = groups => groups.every(({slot, worker, revision}) => {
    const row = selectState.get(slot);
    return row && row.worker === worker && fromRow(row).revision === revision;
  });
  return {
    advance(slot, worker, profile) {
      assert([slot, worker, profile].every(x => typeof x === "string" && x.length > 0));
      return fromRow(changeState.get(slot, worker, profile));
    },
    state(slot) {
      const row = selectState.get(slot);
      return row ? fromRow(row) : null;
    },
    publish(plan, envelopes, target = null) {
      const jobs = plan.flatMap(({supports, probe}) => [...supports, probe]);
      const batch = jobs[0]?.batch;
      if (!batch || !jobs.every(job => job.batch === batch) || new Set(plan.map(group => group.slot)).size !== plan.length) {
        return {status: "HOLD", reason: "PLAN"};
      }
      const decision = verifiedProbeDecision(plan, envelopes, trustKey);
      if (decision.action === "HOLD") return {status: "HOLD", reason: "PROOF_OR_RISK"};
      const groups = plan.map(({slot, worker, revision, supports, probe}) => ({
        slot, worker, revision, supports: supports.map(recordedRequest), probe: recordedRequest(probe),
      }));
      const record = {schema: "rtm/probe-publication/1", batch, groups, policy: probePolicy, decision, receipts: envelopes};
      if (target !== null) {
        const binding = targetBinding(target);
        if (!binding || !groups.some(group => group.slot === binding.slot) ||
          !jobs.every(job => job.contract === binding.contract)) return {status: "HOLD", reason: "TARGET"};
        record.target = binding;
      }
      const bytes = canonical(record);
      return transaction(db, true, () => {
        if (!current(groups)) return {status: "HOLD", reason: "STALE"};
        const existing = selectDecision.get(batch);
        if (existing) return existing.record === bytes ? {status: "EXISTING", decision} : {status: "HOLD", reason: "CONFLICT"};
        insertDecision.run(batch, bytes);
        return {status: "PUBLISHED", decision};
      });
    },
    execute(batch, target, restore) {
      return transaction(db, true, () => {
        const record = historical(batch);
        if (record?.decision.action !== "PROCEED") return {status: "HOLD", reason: "NOT_PROCEED"};
        const binding = targetBinding(target);
        if (!record.target || !binding || canonical(record.target) !== canonical(binding)) {
          return {status: "HOLD", reason: "TARGET"};
        }
        const existing = selectExecution.get(batch);
        if (existing) return {status: "EXISTING", receipt: JSON.parse(existing.receipt)};
        if (!current(record.groups)) return {status: "HOLD", reason: "STALE"};
        const receipt = {batch, target: binding, output: restore(target)};
        insertExecution.run(batch, canonical(receipt));
        return {status: "EXECUTED", receipt};
      });
    },
    historical,
    current(batch) {
      return transaction(db, false, () => {
        const record = historical(batch);
        return record && current(record.groups) ? record : null;
      });
    },
    close() {
      db.close();
    },
  };
}
