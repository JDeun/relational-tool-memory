import assert from "node:assert/strict";
import {replay} from "./evidence-contract-v0.2.mjs";
import {conditional, pairMemory} from "./m4-joint-pair-state.mjs";

function profile(n, k, withRepair) {
  const state = pairMemory(), events = [];
  let active = replay([], 0);
  function record(ev) {
    const seq = events.length + 1;
    const before = ev.target ? active.archive.get(ev.target) : null;
    events.push({id: `e-${seq}`, seq, at: seq, ...ev});
    active = replay(events, seq);
    assert(state.replace(before, ev.record) <= 2);
  }

  const right = [];
  for (const left of [0, 1]) for (let i = 0; i < n; i++) {
    const group = `${left}-${i}`;
    for (const role of ["left", "right"]) {
      const entity = `${role}-${group}`, y = role === "left" || i < k ? left : 1 - left;
      const row = {entity, revision: `${entity}/1`, kind: "observation", group, value: [y], assignment: [1],
        observedAt: 0, validFrom: 0, validTo: null,
        scope: {tool: "paired-workflow", version: "1", environment: "public", function: role}};
      record({op: "ADD", record: row});
      if (role === "right") right.push(row);
    }
  }

  function read(diagonal) {
    const values = state.counts();
    const expected = Array(25).fill(0);
    expected[0] = expected[6] = diagonal;
    expected[1] = expected[5] = n - diagonal;
    assert.deepEqual(values, expected);
    const vector = state.vector();
    const direct = [(n - diagonal) / n, diagonal / n];
    assert(direct.every((value, y) => Math.abs(value - conditional(vector, y)[1]) <= 1e-12));
    return {diagonal, vector, direct};
  }

  const clean = read(k);
  if (!withRepair) return {n, k, clean};
  const i = k > n / 2 ? 0 : k;
  const pair = [right[i], right[n + i]];
  const wrong = pair.map((row, r) => ({...row, group: pair[1 - r].group, revision: `${row.entity}/2`}));
  pair.forEach((row, r) => record({op: "CORRECT", target: row.revision, record: wrong[r], reason: "wrong pairing"}));
  const dirty = read(k + (k > n / 2 ? -1 : 1));
  wrong.forEach((row, r) => record({op: "CORRECT", target: row.revision,
    record: {...pair[r], revision: `${row.entity}/3`}, reason: "restore observed pairing"}));
  const restored = read(k);
  assert.deepEqual(restored, clean);
  return {n, k, clean, dirty, restored};
}

const train = [2, 4, 6, 8, 10, 12, 14].map(k => profile(16, k, false));
const held = [[16, [1, 3, 5, 7, 9, 11, 13, 15]], [8, [1, 3, 5, 7]], [24, [3, 7, 17, 21]]]
  .map(([n, ks]) => ({n, profiles: ks.map(k => profile(n, k, true))}));
process.stdout.write(JSON.stringify({schema: "rtm/m4-pair-lm-fixture/1", train, held}) + "\n");
