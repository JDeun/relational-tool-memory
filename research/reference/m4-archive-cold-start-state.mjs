import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {roles, tripleMemory} from "./m4-joint-triple-state.mjs";

const cases = JSON.parse(readFileSync(0, "utf8"));
const result = cases.flatMap(({tool, history, repairs}) => {
  assert.equal(history.length, 256);
  return [[0, 0], [0, 1], [1, 0], [1, 1]].map(([a, b], mask) => {
    const matches = ([first, second]) => first === a && second === b;
    const support = history.filter(row => !matches(row));
    const chosen = history.findIndex(matches);
    assert(chosen >= 0);
    assert.equal(repairs[mask].index, chosen);
    const original = history[chosen];
    const restored = repairs[mask].outcome;
    assert.equal(restored, original[2]);
    const scope = {tool, version: "178", environment: "public"};
    const memory = tripleMemory(scope);
    function row(group, slot, value, revision = 1) {
      const entity = `${group}/${roles[slot]}`;
      return {kind: "observation", entity, revision: `${entity}/${revision}`, group,
        value: [value], scope: {...scope, function: roles[slot]}};
    }
    function verify(extra) {
      const expected = Array(125).fill(0);
      for (const [x, y, z] of extra ? [...support, extra] : support) expected[x * 25 + y * 5 + z]++;
      assert.deepEqual(memory.counts(), expected);
      return [0, 1].flatMap(x => [0, 1].flatMap(y => [0, 1].map(z => expected[x * 25 + y * 5 + z])));
    }
    for (const [group, values] of support.entries()) {
      for (const [slot, value] of values.entries()) assert.equal(memory.replace(null, row(group, slot, value)), 1);
    }
    const counts = {empty: verify()};
    assert.equal(memory.replace(null, row("new", 0, a)), 1);
    assert.equal(memory.replace(null, row("new", 1, b)), 1);
    counts.partial = verify();
    const active = row("new", 2, original[2]);
    assert.equal(memory.replace(null, active), 1);
    counts.observed = verify(original);
    const wrong = row("new", 2, 1 - original[2], 2);
    assert.equal(memory.replace(active, wrong), 1);
    counts.erroneous = verify([a, b, 1 - original[2]]);
    const reread = row("new", 2, restored, 3);
    assert.equal(memory.replace(wrong, reread), 1);
    counts.restored = verify([a, b, restored]);
    assert.equal(memory.replace(reread, null), 1);
    counts.retracted = verify();
    assert.deepEqual(counts.empty, counts.partial);
    assert.deepEqual(counts.empty, counts.retracted);
    assert.deepEqual(counts.observed, counts.restored);
    return {tool, mask, chosen, counts};
  });
});
process.stdout.write(JSON.stringify(result));
