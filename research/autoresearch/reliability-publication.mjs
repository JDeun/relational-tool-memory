import assert from "node:assert/strict";
import {DatabaseSync} from "node:sqlite";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {boundRead, verifiedPairEvidence} from "./read-receipt.mjs";
import {transaction} from "./probe-publication.mjs";

const id = value => typeof value === "string" && value.length > 0;
const sameWorker = (a, b) => a?.worker === b.worker && a?.revision === b.revision;

function evidence(plan, relation, trustKey) {
  const {batch, groups, last} = plan;
  const requests = [...groups.flatMap(({supports, probe}) => [...supports, probe]), last.request];
  const workers = new Set([...groups, last].map(row => row.worker));
  if (!id(batch) || groups.length !== 5 || requests.length !== 11 || workers.size !== 6 ||
    new Set(requests.map(row => row.id)).size !== 11 || !requests.every(row =>
      row.batch === batch && row.contract === relation.contract) || !sameWorker(last, relation.last) ||
    last.request.role !== "support" || ![0, 1].includes(last.request.normalization)) return null;
  const pairs = [];
  for (const group of groups) {
    const approved = relation.pairs.find(row => sameWorker(group, row));
    if (!approved) return null;
    const observed = verifiedPairEvidence(group, group.receipts, trustKey);
    if (!observed) return null;
    pairs.push({kind: approved.kind, code: 2 * observed.vote + observed.probeBit});
  }
  const unpaired = boundRead(last.request, last.receipt, trustKey);
  return sameWorker(unpaired, relation.last) ? {pairs, last: Number(unpaired.failed) ^ last.request.normalization} : null;
}

export function openReliabilityPublication(path, trustKey, {pairRates, lastRate}) {
  assert(pairRates.length === 2 && pairRates.every(row => row.length === 4 &&
    row.every(p => p > 0 && p < 1) && Math.abs(row.reduce((sum, p) => sum + p, 0) - 1) <= 1e-12));
  assert(lastRate > 0 && lastRate < 1);
  const db = new DatabaseSync(path);
  db.exec(`
    CREATE TABLE IF NOT EXISTS reliability_relation (
      singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
      generation INTEGER NOT NULL CHECK (generation BETWEEN 1 AND 9007199254740991),
      mapping TEXT NOT NULL
    ) STRICT;
    CREATE TABLE IF NOT EXISTS reliability_publication (
      batch TEXT NOT NULL,
      generation INTEGER NOT NULL,
      record TEXT NOT NULL,
      PRIMARY KEY (batch, generation)
    ) STRICT;
  `);
  const setRelation = db.prepare(`
    INSERT INTO reliability_relation VALUES (1, 1, ?)
    ON CONFLICT(singleton) DO UPDATE SET generation = generation + 1, mapping = excluded.mapping
    RETURNING generation
  `);
  const active = db.prepare("SELECT generation, mapping FROM reliability_relation WHERE singleton = 1");
  const insert = db.prepare("INSERT INTO reliability_publication VALUES (?, ?, ?)");
  const get = db.prepare("SELECT record FROM reliability_publication WHERE batch = ? AND generation = ?");
  const lookup = (batch, generation) => {
    const row = get.get(batch, generation);
    return row ? JSON.parse(row.record) : null;
  };

  return {
    revise({contract, pairs, last}) {
      const all = [...pairs, last];
      assert(id(contract) && pairs.length === 5 && pairs.every(row => [0, 1].includes(row.kind)) &&
        all.every(row => id(row.worker) && id(row.revision)) && new Set(all.map(row => row.worker)).size === 6);
      return setRelation.get(canonical({contract, pairs, last})).generation;
    },
    publish(plan, expectedGeneration) {
      return transaction(db, true, () => {
        const relation = active.get();
        if (!relation || relation.generation !== expectedGeneration) return {status: "HOLD", reason: "STALE_RELATION"};
        const mapping = JSON.parse(relation.mapping);
        const observed = evidence(plan, mapping, trustKey);
        if (!observed) return {status: "HOLD", reason: "PROOF"};
        const [p0, p1] = [0, 1].map(y => observed.pairs.reduce((mass, {kind, code}) =>
          mass * pairRates[kind][code ^ (2 * y)], observed.last ^ y ? lastRate : 1 - lastRate));
        const failProbability = p1 / (p0 + p1);
        const action = failProbability <= 0.1 ? "PROCEED" : failProbability >= 0.9 ? "SKIP" : "HOLD";
        const decision = {action, failProbability};
        if (action === "HOLD") return {status: "HOLD", reason: "RISK", decision, observed};
        const record = {generation: expectedGeneration, mapping, decision, observed,
          receipts: [...plan.groups.flatMap(group => group.receipts), plan.last.receipt]};
        const old = lookup(plan.batch, expectedGeneration);
        if (old) return canonical(old) === canonical(record) ? {status: "EXISTING", decision, observed} : {status: "HOLD", reason: "CONFLICT"};
        insert.run(plan.batch, expectedGeneration, canonical(record));
        return {status: "PUBLISHED", decision, observed};
      });
    },
    historical: lookup,
    current(batch) {
      return transaction(db, false, () => {
        const generation = active.get()?.generation;
        return generation === undefined ? null : lookup(batch, generation);
      });
    },
    close() {
      db.close();
    },
  };
}
