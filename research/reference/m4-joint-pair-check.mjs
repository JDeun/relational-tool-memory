import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {performance} from "node:perf_hooks";
import {replay} from "./evidence-contract-v0.2.mjs";
import {conditional, pairMemory} from "./m4-joint-pair-state.mjs";
import {identity, pairings, snapshot} from "./m4-pairing-fixture.mjs";

const start = performance.now();
const outcomes = [0, 1, 2, 3, 4];
const norm = (a, b) => Math.max(...a.flatMap((row, i) => row.map((p, j) => Math.abs(p - b[i][j]))));

function direct(rows) {
  const byGroup = new Map();
  for (const row of rows) {
    if (!byGroup.has(row.group)) byGroup.set(row.group, {left: [], right: []});
    byGroup.get(row.group)[row.scope.function].push(row.value[0]);
  }
  const matrix = outcomes.map(() => outcomes.map(() => 0));
  for (const {left, right} of byGroup.values()) {
    if (left.length === 1 && right.length === 1 && left[0] >= 0 && right[0] >= 0) matrix[left[0]][right[0]]++;
  }
  const predictions = matrix.map(row => {
    const total = row.reduce((a, b) => a + b, 0);
    return row.map(value => total > 0 ? value / total : 1 / outcomes.length);
  });
  return {counts: matrix.flat(), predictions, groups: byGroup.size};
}

function observation(entity, role, group, y, version = 1) {
  return {kind: "observation", entity, revision: `${entity}/${version}`, observedAt: 0, validFrom: 0, validTo: null,
    scope: {tool: "paired-workflow", version: "1", environment: "public", function: role}, group, value: [y], assignment: [1]};
}

function journal() {
  const state = pairMemory();
  let current = replay([], 0), events = [];
  const metrics = {events: 0, maxGroupsPerEvent: 0, groupUpdates: 0, scanGroups: 0, duplicateReceipts: 0,
    rejected: 0, maxForecastError: 0};

  function apply(ev) {
    const log = [...events, ev];
    const fresh = replay(log, ev.seq);
    if (fresh.seq === current.seq) {
      assert.deepEqual(fresh.active, current.active);
      metrics.duplicateReceipts++;
    } else {
      const before = ev.target ? current.archive.get(ev.target) : null;
      const touched = state.replace(before, ev.record ?? null);
      metrics.maxGroupsPerEvent = Math.max(metrics.maxGroupsPerEvent, touched);
      metrics.groupUpdates += touched;
      metrics.events++;
    }
    const rows = [...fresh.active.values()];
    const reference = direct(rows);
    metrics.scanGroups += reference.groups;
    const counts = state.counts();
    assert.deepEqual(counts, reference.counts);
    const memory = state.vector();
    assert(memory.length === 32 && memory.slice(26).every(value => value === 0));
    const mass = counts.reduce((sum, value) => sum + value, 0);
    assert.equal(memory[25], mass / (mass + 0.25));
    assert(Math.abs(memory.slice(0, 25).reduce((sum, p) => sum + p, 0) - memory[25]) <= 1e-12);
    const predictions = outcomes.map(y => conditional(memory, y));
    metrics.maxForecastError = Math.max(metrics.maxForecastError, norm(predictions, reference.predictions));
    current = fresh;
    events = log;
    return {counts, predictions};
  }

  function event(op, record, target = undefined) {
    const seq = current.seq + 1;
    return {id: `e-${seq}`, seq, at: seq, op, record, target, reason: target ? "paired observation revision" : undefined};
  }

  return {
    add: record => apply(event("ADD", record)),
    correct: (before, after) => apply(event("CORRECT", after, before.revision)),
    retract: row => apply(event("RETRACT", undefined, row.revision)),
    exerciseRetries(stale) {
      const last = events.at(-1);
      const preserved = state.vector();
      apply(last);
      assert.throws(() => apply({...last, reason: "different receipt"}), /conflicting event retry/);
      assert.throws(() => apply(event("RETRACT", undefined, stale.revision)), /stale or unknown target/);
      metrics.rejected += 2;
      assert.deepEqual(state.vector(), preserved);
    },
    metrics: () => ({...metrics}),
  };
}

function pairedFixture(pairing) {
  const log = journal();
  const rows = snapshot(pairing).map(row => observation(row.capture, row.x[0] === 2 ? "left" : "right", row.g, row.y));
  let head;
  for (const row of rows) head = log.add(row);
  return {log, rows, head};
}

const patterns = new Set();
let maxForecastError = 0;
for (const pairing of pairings) {
  const {log, head} = pairedFixture(pairing);
  patterns.add(JSON.stringify(head.predictions));
  maxForecastError = Math.max(maxForecastError, log.metrics().maxForecastError);
}
const {log, rows, head} = pairedFixture(identity);
const right = [rows[4], rows[6]];
const move = (row, group, y, version) => observation(row.entity, row.scope.function, group, y, version);
const wrong = right.map((row, i) => move(row, right[1 - i].group, row.value[0], 2));
log.correct(right[0], wrong[0]);
const wrongHead = log.correct(right[1], wrong[1]);
log.correct(wrong[0], move(right[0], right[0].group, right[0].value[0], 3));
const restored = log.correct(wrong[1], move(right[1], right[1].group, right[1].value[0], 3));
const pairingCorrection = {wrongDelta: norm(head.predictions, wrongHead.predictions), restoreError: norm(head.predictions, restored.predictions)};
assert.deepEqual(restored.counts, head.counts);
maxForecastError = Math.max(maxForecastError, log.metrics().maxForecastError);

function stress(size) {
  const ledger = journal();
  const rightRows = [];
  let full;
  for (let i = 0; i < size; i++) {
    const g = `p-${i}`;
    ledger.add(observation(`left-${i}`, "left", g, i % 5));
    const row = observation(`right-${i}`, "right", g, Math.floor(i / 5) % 5);
    full = ledger.add(row);
    rightRows.push(row);
  }
  assert.equal(full.counts.reduce((sum, count) => sum + count, 0), size);
  const initial = ledger.metrics();
  const restoreErrors = [], changes = [];
  function adjust(i, y, group = rightRows[i].group) {
    const old = rightRows[i];
    const version = Number(old.revision.split("/").at(-1)) + 1;
    const next = move(old, group, y, version);
    const result = ledger.correct(old, next);
    rightRows[i] = next;
    return result;
  }
  const note = (changed, restoredView) => {
    changes.push(norm(full.predictions, changed.predictions));
    restoreErrors.push(norm(full.predictions, restoredView.predictions));
    assert.deepEqual(full.counts, restoredView.counts);
  };
  const stale = rightRows[0];
  note(adjust(0, 4), adjust(0, 0));
  adjust(1, 0, "p-7");
  const switched = adjust(7, 1, "p-1");
  adjust(1, 0, "p-1");
  note(switched, adjust(7, 1, "p-7"));
  note(adjust(7, -1), adjust(7, 1));
  const lost = ledger.retract(rightRows[4]);
  note(lost, ledger.add(observation("right-4-replacement", "right", "p-4", 0)));
  ledger.exerciseRetries(stale);
  const final = ledger.metrics();
  return {size, updates: final.events - initial.events, maxGroupsPerEvent: final.maxGroupsPerEvent,
    groupUpdates: final.groupUpdates - initial.groupUpdates, fullScanGroups: final.scanGroups - initial.scanGroups,
    duplicateReceipts: final.duplicateReceipts, invalidEventsRejected: final.rejected,
    maxForecastError: final.maxForecastError, changes, maxRestore: Math.max(...restoreErrors)};
}

const runs = [64, 256].map(stress);
const keep = pairings.length === 24 && patterns.size === 3 && maxForecastError <= 1e-12 && pairingCorrection.wrongDelta > 0
  && pairingCorrection.restoreError <= 1e-12 && runs.every(run => run.maxGroupsPerEvent <= 2
    && run.maxForecastError <= 1e-12 && run.maxRestore <= 1e-12 && run.changes.every(delta => delta > 0)
    && run.duplicateReceipts === 1 && run.invalidEventsRejected === 2);
assert(performance.now() - start <= 30_000);
const round = (_, value) => typeof value === "number" ? Number(value.toFixed(13)) : value;
const output = JSON.stringify({run: "143", pairings: pairings.length, directPatterns: patterns.size,
  maxForecastError, pairingCorrection, runs, keep}, round, 2) + "\n";
const args = process.argv.slice(2);
if (args.length === 2 && args[0] === "--verify") assert.equal(output, readFileSync(args[1], "utf8"));
else {
  assert.equal(args.length, 0, "usage: m4-joint-pair-check.mjs [--verify REPORT]");
  process.stdout.write(output);
}
