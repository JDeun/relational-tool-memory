import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {fileURLToPath} from "node:url";
import {C, shapes} from "../reference/math-backward-v0.2.mjs";
import {initialize} from "../reference/freeze-budget-v1.mjs";
import {quantize, sealDecision} from "../reference/freeze-decision-v1.mjs";
import {budgetRows, weightedForward} from "../reference/math-parallel-pilot-v0.7.mjs";
import {relationGraph, replay, synthetic} from "../reference/math-parallel-pilot-v0.8.mjs";

const device = process.argv[2] ?? "cpu";
assert(["cpu", "cuda"].includes(device), "usage: node research/runtime/check-parity.mjs [cpu|cuda]");
const original = [
  synthetic("call-1", 0), synthetic("retry-1", 0, {g: "call-1", y: 1}),
  synthetic("call-2", 1, {y: 2}), synthetic("call-3", 0, {y: null}),
  synthetic("call-4", 1, {fields: 3, y: 4}),
];
const revised = original.map(row => row.revision === "call-3"
  ? {...row, revision: "correction-3", y: 3} : row);
const query = {x: original[0].x, y: 0, p0: [.8, .05, .05, .05, .05]};
const partial = {...original[4], x: [1, ...original[4].x.slice(1)]};
const fixture = [
  {id: "observed", query, rows: original, history: [original]},
  {id: "corrected", query: {...query, y: 3}, rows: revised, history: [original, revised]},
  {id: "partial-support", query, rows: [...revised.slice(0, -1), partial], history: [[...revised.slice(0, -1), partial]]},
  {id: "out-of-vocabulary", query: {...query, x: [1, ...query.x.slice(1)]}, rows: revised, history: [revised]},
  {id: "empty-unlabeled", query: {...query, y: null}, rows: [], history: [[]]},
];

const params = {A: initialize(11, "A"), B: initialize(11, "B")};
const ref = [], cases = [];
for (const scenario of fixture) {
  const {query, rows, history} = scenario;
  const structure = replay(params.B, history).at(-1);
  ref.push(weightedForward(params.A, query, rows, "A"),
    relationGraph(params.B, query, rows, structure));
  const weighted = budgetRows(rows).rows;
  cases.push({kind: "A", params: params.A, query, rows: weighted},
    {kind: "B", params: params.B, query, rows: weighted, structure});
}
assert.notDeepEqual(ref[1].state, ref[3].state, "correction changes the persisted state");
const python = process.env.PYTHON || "python3";
const runtime = fileURLToPath(new URL("./rtm_forward.py", import.meta.url));
const run = spawnSync(python, [runtime, device], {
  input: JSON.stringify({constants: C, shapes, cases}), encoding: "utf8", maxBuffer: 8 * 1024 ** 2,
});
if (run.error) throw run.error;
if (run.status !== 0) {
  throw new Error(`PyTorch parity exited with ${run.status}: ${run.stderr}`);
}
const got = JSON.parse(run.stdout);
assert.equal(got.results.length, ref.length);
const errors = {};

function compare(name, actual, expected, limit) {
  assert.equal(actual.length, expected.length, name);
  let maximum = 0;
  for (let i = 0; i < actual.length; i++) {
    assert(Number.isFinite(actual[i]), name);
    maximum = Math.max(maximum, Math.abs(actual[i] - expected[i]));
  }
  assert(maximum <= limit, `${name} max error ${maximum} > ${limit}`);
  errors[name] = Math.max(errors[name] ?? 0, maximum);
}

const flatState = state => state.flatMap(row => [row.n, ...row.S]);
for (let i = 0; i < ref.length; i++) {
  const actual = got.results[i], expected = ref[i];
  compare("probability", actual.p, expected.p, 1e-5);
  assert.deepEqual(quantize(actual.p), quantize(expected.p), "exact probability simplex");
  compare("state", flatState(actual.state), flatState(expected.state), 1e-8);
  for (const name of ["h", "hp", "mE", "mR"]) compare(name, actual[name], expected[name], 1e-8);
  if (expected.loss === null) {
    assert.equal(actual.loss, null);
    assert.equal(actual.grad, null);
  } else {
    compare("loss", [actual.loss], [expected.loss], 1e-8);
    compare("gradient", actual.grad, expected.grad, 1e-8);
  }
}
const admission = fixture.map(({id, query, rows}) => {
  const groups = new Map(rows.map(row => [row.cluster, true]));
  for (const row of rows) if (row.y === null) groups.set(row.cluster, false);
  return {id, completeScope: query.x.every(category => category >= 2),
    totalGroups: groups.size, knownGroups: [...groups.values()].filter(Boolean).length};
});
function decision(results) {
  const evaluator = sealDecision({alpha: .05, minGain: .01, searchGroups: ["fixture-search"],
    holdoutGroups: fixture.map(({id}, i) => ({id: `group-${id}`, queries: [{id, baseline: results[2 * i].p}]})),
    candidates: [{id: "B", forecasts: fixture.map(({id}, i) => ({id, p: results[2 * i + 1].p}))}],
  }, admission);
  const {results: scores, selected} = evaluator.evaluate(fixture.map(({id, query}) => ({id, y: query.y})));
  return {scores, selected};
}
const verdict = decision(got.results);
assert.deepEqual(verdict, decision(ref), "exact adoption and abstention");
const {accepted, totalWeight} = verdict.scores[0];
assert(0n < BigInt(accepted) && BigInt(accepted) < BigInt(totalWeight), "covers acceptance and abstention");
console.log(JSON.stringify({platform: process.platform, architecture: process.arch,
  node: process.version, python: got.python, pytorch: got.pytorch, device: got.device,
  scenarios: fixture.map(({id}) => id), forwards: ref.length,
  gradientCoordinates: ref.filter(out => out.grad !== null).length * params.A.length,
  maxAbsoluteError: errors, exactDecision: true}, null, 2));
