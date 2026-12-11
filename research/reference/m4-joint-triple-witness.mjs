import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
import {replay} from "./evidence-contract-v0.2.mjs";
import {conditional, roles, tripleMemory} from "./m4-joint-triple-state.mjs";

const contexts = [[0, 0], [0, 1], [1, 0], [1, 1]];
const outcomes = [0, 1, 2, 3, 4];

function near(first, second) {
  assert.equal(first.length, second.length);
  assert(first.every((value, index) => Math.abs(value - second[index]) <= 1e-12));
}

function direct(active) {
  const buckets = Map.groupBy(active.values(), row => row.group);
  const observations = [];
  for (const rows of buckets.values()) {
    if (rows.length !== 3) continue;
    const values = roles.map(role => rows.filter(row => row.scope.function === role).map(row => row.value[0]));
    if (values.every(view => view.length === 1 && view[0] >= 0)) observations.push(values.flat());
  }
  return observations;
}

function ledger(tool, version = "156") {
  const scope = {tool, version, environment: "public"};
  const memory = tripleMemory(scope);
  const events = [];
  let state = replay([], 0), visited = 0, maxProbabilityError = 0, checked = 0;
  function compare() {
    const triples = direct(state.active);
    const counts = outcomes.flatMap(a => outcomes.flatMap(b => outcomes.map(c =>
      triples.filter(tuple => tuple[0] === a && tuple[1] === b && tuple[2] === c).length)));
    assert.deepEqual(memory.counts(), counts);
    for (const a of outcomes) for (const b of outcomes) {
      const row = triples.filter(tuple => tuple[0] === a && tuple[1] === b);
      const reference = outcomes.map(c => row.length ? row.filter(tuple => tuple[2] === c).length / row.length : 1 / 5);
      const probability = conditional(memory.row(a, b));
      for (const c of outcomes) maxProbabilityError = Math.max(maxProbabilityError, Math.abs(reference[c] - probability[c]));
    }
    assert(maxProbabilityError <= 1e-12);
    checked++;
  }
  function apply(op, record, target) {
    const seq = state.seq + 1;
    const event = {id: `${tool}/${seq}`, seq, at: seq, op, record, target, reason: target && "triple evidence revision"};
    const next = replay([...events, event], seq);
    const before = target && state.archive.get(target);
    visited = Math.max(visited, memory.replace(before, record));
    assert(visited <= 2);
    state = next;
    events.push(event);
    compare();
  }
  return {
    add(group, role, result, name = `${group}/${role}`) {
      const row = {kind: "observation", entity: name, revision: `${name}/1`, group,
        value: [result], assignment: [1], scope: {...scope, function: role},
        observedAt: 0, validFrom: 0, validTo: null};
      apply("ADD", row);
      return row;
    },
    correct(prior, result, group = prior.group) {
      const row = {...prior, revision: `${prior.entity}/${state.seq + 1}`, group, value: [result]};
      apply("CORRECT", row, prior.revision);
      return row;
    },
    retract(prior) {
      apply("RETRACT", undefined, prior.revision);
    },
    checkRetries() {
      const latest = events.at(-1);
      assert.deepEqual(replay([...events, latest], state.seq).active, state.active);
      compare();
      assert.throws(() => replay([...events, {...latest, reason: "conflict"}], state.seq), /conflicting event retry/);
      compare();
    },
    read() {
      const triples = direct(state.active);
      const pairs = [[0, 1], [0, 2], [1, 2]].map(([i, j]) =>
        outcomes.flatMap(a => outcomes.map(b => triples.filter(tuple => tuple[i] === a && tuple[j] === b).length)));
      const forecast = contexts.map(([a, b]) => conditional(memory.row(a, b))[1]);
      return {pairs, forecast};
    },
    audit: () => ({maxUpdatedGroups: visited, maxProbabilityError, checked}),
  };
}

export function replayTriples({tool, world, observations, dirty: wrong, rereads}, version) {
  const targets = wrong.map(([index]) => index);
  assert.equal(new Set(targets).size, targets.length);
  assert.deepEqual(rereads.map(([index]) => index), targets);
  const state = ledger(tool, version);
  const entries = observations.map((observed, index) =>
    roles.map((role, i) => state.add(`obs${index}`, role, observed[i])));
  const baseline = state.read();
  const edited = [];
  for (const [index, value] of wrong) {
    const row = entries[index][2];
    assert.equal(value, 1 - row.value[0]);
    edited.push(state.correct(row, value));
  }
  const dirty = state.read();
  assert.deepEqual(dirty.pairs, baseline.pairs);
  for (let i = 0; i < rereads.length; i++) {
    const [index, value] = rereads[i];
    assert.equal(value, entries[index][2].value[0]);
    state.correct(edited[i], value);
  }
  const restored = state.read();
  assert.deepEqual(restored, baseline);
  return {tool, world, baseline, dirty, restored, ...state.audit()};
}

function evaluate(observed) {
  assert.equal(observed.observations.length, 16);
  assert.deepEqual(observed.dirty.map(([index]) => index), [1, 2, 5, 6, 9, 10, 13, 14]);
  const result = replayTriples(observed, "156");
  const {world, baseline, dirty} = result;
  const desired = contexts.map(([a, b]) => (a ^ b ^ world) === 1 ? 0.75 : 0.25);
  const pair = outcomes.flatMap(a => outcomes.map(b => a < 2 && b < 2 ? 4 : 0));
  assert.deepEqual(baseline.pairs, [pair, pair, pair]);
  near(baseline.forecast, desired);
  near(dirty.forecast, desired.map(value => 1 - value));
  const maxExcessBrier = Math.max(...desired.map((probability, index) =>
    2 * (baseline.forecast[index] - probability) ** 2));
  return {...result, maxExcessBrier};
}

function revisionContract() {
  const state = ledger("contract");
  const [, , oldC] = roles.map((role, i) => state.add("first", role, i + 2));
  const [, , secondC] = roles.map((role, i) => state.add("second", role, 4 - i));
  const missing = state.correct(oldC, -1);
  const complete = state.correct(missing, 4);
  const duplicated = state.add("first", "c", 0, "duplicate-role");
  state.retract(duplicated);
  const moved = state.correct(complete, 4, "second");
  state.retract(secondC);
  const home = state.correct(moved, 4, "first");
  assert.throws(() => state.retract(moved), /stale or unknown target/);
  state.retract(home);
  state.checkRetries();
  const audit = state.audit();
  assert.equal(audit.maxUpdatedGroups, 2);
  return audit;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const {evidenceDigest, calls, cases} = JSON.parse(readFileSync(0, "utf8"));
  assert.equal(cases.length, 4);
  assert.equal(calls, 224);
  const rows = cases.map(evaluate);
  for (const tool of ["compression", "csv"]) {
    const [first, other] = rows.filter(row => row.tool === tool);
    assert.deepEqual(first.baseline.pairs, other.baseline.pairs);
    assert.deepEqual(first.dirty.forecast, other.baseline.forecast);
  }
  const bound = 2 * ((0.75 - 0.25) / 2) ** 2;
  assert(rows.every(row => row.baseline.forecast.every(value => Math.abs(2 * (0.5 - value) ** 2 - bound) <= 1e-12)));
  process.stdout.write(JSON.stringify({run: "156", evidenceDigest, calls, conditionalRows: 16,
    pairOnlyMinimaxBrierExcess: bound, tripleMaxExcessBrier: Math.max(...rows.map(row => row.maxExcessBrier)),
    revisionContract: revisionContract(), rows, keep: true}));
}
