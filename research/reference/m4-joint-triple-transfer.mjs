import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {replayTriples} from "./m4-joint-triple-witness.mjs";

const contexts = [[0, 0], [0, 1], [1, 0], [1, 1]];
const base = [[5, 4], [4, 3], [7, 6], [6, 5]];
const tools = ["uint32", "json"];
const {evidenceDigest, calls, cases} = JSON.parse(readFileSync(0, "utf8"));
assert.equal(calls, 544);
assert.deepEqual(cases.map(({tool, world}) => [tool, world]), tools.flatMap(tool => [[tool, 0], [tool, 1]]));

const rows = cases.map(input => {
  const {world, observations, dirty} = input;
  assert.equal(observations.length, 40);
  let offset = 0;
  const targets = [];
  const support = contexts.map(([a, b], i) => {
    const bias = (a ^ b ^ world) === 0 ? 2 : -2;
    const without = base[i][0] + bias;
    const withResult = base[i][1] - bias;
    const expected = Array.from({length: without + withResult}, (_, index) => [a, b, Number(index >= without)]);
    assert.deepEqual(observations.slice(offset, offset + expected.length), expected);
    for (let j = 0; j < 4; j++) targets.push([offset + (bias > 0 ? 0 : without) + j, Number(bias > 0)]);
    offset += expected.length;
    return expected.length;
  });
  assert.deepEqual(dirty, targets);
  const row = replayTriples(input, "158");
  assert.equal(row.checked, 152);
  return {...row, support};
});
for (const tool of tools) {
  const [plus, minus] = rows.filter(row => row.tool === tool);
  assert.deepEqual(plus.baseline.pairs, minus.baseline.pairs);
  assert.deepEqual(plus.dirty.forecast, minus.baseline.forecast);
  assert.deepEqual(minus.dirty.forecast, plus.baseline.forecast);
}
process.stdout.write(JSON.stringify({evidenceDigest, calls, rows}));
