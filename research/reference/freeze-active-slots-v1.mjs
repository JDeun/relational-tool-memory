import assert from "node:assert/strict";
import {initialize, sealWorkBudget} from "./freeze-budget-v1.mjs";
import {quantize} from "./freeze-decision-v1.mjs";
import {evolve, observations, relationGraph, synthetic} from "./math-parallel-pilot-v0.8.mjs";

const initial = {next: 1, slots: []};
const a = synthetic("a", 0), b = synthetic("b", 1, {y: 4});
const missing = {...synthetic("missing", 0, {y: null}), x: [1, ...a.x.slice(1)]};
const corrected = {...a, revision: "a2", y: 4};
const full = Array.from({length: 36}, (_, i) => synthetic(`full-${i}`, i % 2));
const testCases = [
  {name: "empty", rows: []},
  {name: "active", rows: [a, b]},
  {name: "unknown support", rows: [a, missing]},
  {name: "unknown query", rows: [a, b], x: missing.x},
  {name: "corrected", rows: [corrected, b]},
  {name: "all slots active", rows: full, structure: {next: 37,
    slots: full.map((row, i) => ({id: i + 1, members: [row.revision]}))}},
];

let comparedCoordinates = 0;
const budgets = [];
for (const seed of [11, 23, 47]) {
  const params = initialize(seed, "B");
  const batch = testCases.map(({rows, x = a.x, structure}, i) => ({rows,
    query: {x, y: i % 5, g: `query-${i}`},
    structure: structure ?? evolve(initial, observations(params, rows).z)}));
  for (const [i, {rows, query, structure}] of batch.entries()) {
    const prior = relationGraph(params, query, rows, structure);
    const active = relationGraph(params, query, rows, structure, true, undefined, {activeOnly: true});
    assert.deepEqual(active, prior, `sparse equivalence: ${testCases[i].name}`);
    assert.deepEqual(quantize(active.p), quantize(prior.p));
    comparedCoordinates += active.grad.length;
  }
  const reference = batch.map(({query, rows}) => ({...query, support: rows.map(({x, y, g}) => ({x, y, g}))}));
  const dense = sealWorkBudget("a".repeat(64), reference, batch, seed);
  const active = sealWorkBudget("a".repeat(64), reference, batch, seed, {activeOnly: true});
  assert.notEqual(active.binding, dense.binding);
  assert.deepEqual(active.limits, dense.limits);
  const counts = {seed};
  for (const grad of [false, true]) {
    const l = dense.evaluate("B", params, grad), r = active.evaluate("B", params, grad);
    assert.equal(r.loss, l.loss);
    assert.deepEqual(r.grad, l.grad);
    assert(r.work < l.work);
    counts[grad ? "gradient" : "forward"] = {dense: l.work, active: r.work};
  }
  budgets.push(counts);
}
console.log(JSON.stringify({cases: testCases.length, seeds: budgets.length, comparedCoordinates, budgets}, null, 2));
