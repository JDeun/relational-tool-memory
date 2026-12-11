import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {roles, tripleMemory} from "./m4-joint-triple-state.mjs";

const cases = JSON.parse(readFileSync(0, "utf8"));
const includeTrace = process.argv.includes("--trace");
const reports = cases.map(({tool, observations, corrections}) => {
  assert.equal(observations.length, 256);
  assert.deepEqual(corrections.map(([index]) => index), Array.from({length: 16}, (_, index) => 16 * index));
  const scope = {tool, version: "168", environment: "public"};
  const memory = tripleMemory(scope);
  const trace = [];
  const rows = observations.map((values, group) => values.map((value, slot) => {
    const entity = `${group}/${roles[slot]}`;
    const row = {kind: "observation", entity, revision: `${entity}/1`, group, value: [value],
      scope: {...scope, function: roles[slot]}};
    assert.equal(memory.replace(null, row), 1);
    return row;
  }));
  function verify() {
    const expected = Array(125).fill(0);
    for (const row of rows) {
      const [a, b, c] = row.map(record => record.value[0]);
      assert([a, b, c].every(value => value === 0 || value === 1));
      expected[a * 25 + b * 5 + c]++;
    }
    assert.deepEqual(memory.counts(), expected);
    return [0, 1].flatMap(a => [0, 1].flatMap(b => [0, 1].map(c => expected[a * 25 + b * 5 + c])));
  }
  function edit(index, result, version) {
    const previous = rows[index][2];
    const next = {...previous, value: [result], revision: `${previous.entity}/${version}`};
    assert.equal(memory.replace(previous, next), 1);
    rows[index][2] = next;
    const counts = verify();
    if (includeTrace) trace.push({index, counts});
  }
  const baseline = verify();
  for (const [index, result] of corrections) edit(index, 1 - result, 2);
  const dirty = verify();
  for (const [index, result] of corrections) edit(index, result, 3);
  const restored = verify();
  assert.deepEqual(restored, baseline);
  return {tool, baseline, dirty, restored, checkedEdits: corrections.length * 2, ...(includeTrace ? {trace} : {})};
});
process.stdout.write(JSON.stringify(reports));
