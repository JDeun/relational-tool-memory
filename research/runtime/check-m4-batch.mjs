import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {readFileSync} from "node:fs";
import {performance} from "node:perf_hooks";
import {fileURLToPath} from "node:url";
import {quantize} from "../reference/freeze-decision-v1.mjs";
import {initialize, objectiveB} from "../reference/freeze-budget-v1.mjs";
import {C, shapes} from "../reference/math-backward-v0.2.mjs";
import {layout, objective} from "../reference/math-comparators-v0.2.mjs";
import {budgetRows, weightedForward} from "../reference/math-parallel-pilot-v0.7.mjs";
import {relationGraph, replay} from "../reference/math-parallel-pilot-v0.8.mjs";
import {pilotViews} from "../reference/m4-pilot-views.mjs";

const started = performance.now();
const [, , device = "cpu", mode, expectedReport] = process.argv;
assert(["cpu", "cuda"].includes(device) && (process.argv.length <= 3 || process.argv.length === 5 && mode === "--verify"));
const {fixtureDigest, support, training, heldout, scale, prior} = await pilotViews(process.stdin, {full: true});
const withPrior = row => ({...row, p0: prior});
const train = training.map(withPrior);
const known = train.filter(row => row.y !== null);
const grouped = [known[0], {...known[1], g: known[0].g, y: null}, known[2]];
const queries = [...heldout.seen, ...heldout.search].map(row => withPrior({...row, y: null}));
const revised = support.findIndex(row => row.y !== null);
assert(revised >= 0);
const corrected = support.map((row, i) => i === revised
  ? {...row, y: (row.y + 1) % 5, revision: `${row.capture}-2`} : row);
const arch = layout("ER", 64);
const cases = [];
for (const seed of [11, 23, 47]) {
  for (const kind of ["A", "B"]) {
    const params = initialize(seed, kind);
    const views = [support, corrected].map(rows => {
      const structure = kind === "B" ? replay(params, rows.map((_, i) => rows.slice(0, i + 1))).at(-1) : undefined;
      const result = queries.map(query => kind === "A"
        ? weightedForward(params, query, rows, "A", false)
        : relationGraph(params, query, rows, structure, false, undefined, {activeOnly: true}));
      return {rows: budgetRows(rows).rows, structure, expected: {
        p: result.map(r => r.p), mE: result.map(r => r.mE), mR: result.map(r => r.mR),
        sums: result.map(r => r.state.map(slot => slot.S)), counts: result.map(r => r.state.map(slot => slot.n)),
      }};
    });
    const expected = [train, grouped].map(batch => {
      const {loss, grad} = kind === "A"
        ? objective(arch, params, batch.map(query => ({...query, support})))
        : objectiveB(params, batch.map(query => ({query, rows: support, structure: views[0].structure})), {grad: true, activeOnly: true});
      assert(grad?.length === params.length);
      return {loss, grad};
    });
    cases.push({seed, kind, params, views, expected});
  }
}

const runtime = fileURLToPath(new URL("./check_m4_batch.py", import.meta.url));
const remaining = 180_000 - (performance.now() - started);
assert(remaining > 0);
const run = spawnSync(process.env.PYTHON ?? "python3", [runtime, device], {
  input: JSON.stringify({constants: C, shapes, queries, train, grouped, scale: scale.map(withPrior), cases}),
  encoding: "utf8", timeout: Math.floor(remaining), maxBuffer: 16 * 1024 ** 2,
  env: {...process.env, PYTHONDONTWRITEBYTECODE: "1"},
});
if (run.error) throw run.error;
assert.equal(run.status, 0, run.stderr);
const {probabilities, ...measured} = JSON.parse(run.stdout);
let checkedSimplexes = 0;
for (const [i, caseResults] of probabilities.entries()) {
  for (const [j, results] of caseResults.entries()) {
    const expected = cases[i].views[j].expected.p;
    for (const [k, result] of results.entries()) {
      assert.deepEqual(quantize(result), quantize(expected[k]));
      checkedSimplexes++;
    }
  }
}
assert.equal(checkedSimplexes, 6 * 2 * 256);
assert(performance.now() - started <= 180_000);
const report = {run: "090", fixtureDigest, checkedSimplexes, ...measured};
if (expectedReport) {
  const expected = JSON.parse(readFileSync(expectedReport, "utf8"));
  for (const key of ["fixtureDigest", "checkedSimplexes", "scaleQueries", "gradientCoordinates"]) {
    assert.equal(report[key], expected[key]);
  }
  for (const kind of ["A", "B"]) {
    for (const key of ["loss", "gradient_max_abs"]) {
      assert(Math.abs(report.scaledLoss[kind][key] - expected.scaledLoss[kind][key]) <= 1e-8);
    }
  }
} else {
  console.log(JSON.stringify(report, null, 2));
}
