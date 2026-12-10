import assert from "node:assert/strict";
import {initialize} from "../reference/freeze-budget-v1.mjs";
import {weightedForward} from "../reference/math-parallel-pilot-v0.7.mjs";
import {relationGraph, replay, synthetic} from "../reference/math-parallel-pilot-v0.8.mjs";

const original = [
  synthetic("call-1", 0), synthetic("retry-1", 0, {g: "call-1", y: 1}),
  synthetic("call-2", 1, {y: 2}), synthetic("call-3", 0, {y: 3}),
  synthetic("call-4", 1, {fields: 3, y: 4}),
];
const revise = (revision, outcome) => original.map(row => row.revision === "call-3"
  ? {...row, revision, y: outcome} : row);
const history = [original, revise("incorrect-3", 2), revise("corrected-3", 3)];
const query = {x: original[0].x, y: 0, p0: [.8, .05, .05, .05, .05]};
const a = initialize(11, "A");
const b = initialize(11, "B");
const states = replay(b, history);
const results = {
  A: history.map(rows => weightedForward(a, query, rows, "A", false)),
  B: history.map((rows, i) => relationGraph(b, query, rows, states[i], false)),
};
for (const rows of Object.values(results)) {
  for (const row of rows) {
    assert.equal(row.mE.length, 32);
    assert.equal(row.mR.length, 32);
  }
}
const memory = Object.fromEntries(Object.entries(results).map(
  ([track, rows]) => [track, rows.map(row => ({experience: row.mE, relation: row.mR}))],
));
process.stdout.write(JSON.stringify(memory));
