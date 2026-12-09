import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {N, C, shapes, validateParams} from "./math-backward-v0.2.mjs";
import {layout, objective, budgetPlan, WorkBudget, countTape, costZero, addCost, work} from "./math-comparators-v0.2.mjs";
import {evolve, observations, relationGraph, synthetic} from "./math-parallel-pilot-v0.8.mjs";
import {caps} from "./freeze-input-v1.mjs";

const inactiveB = new Set();
let offset = 0;
for (const [name, size] of shapes) {
  const active = name === "slot" ? C.d : name === "scale" ? 1 : size;
  for (let i = active; i < size; i++) inactiveB.add(offset + i);
  offset += size;
}

function initialize(seed, kind) {
  assert([11, 23, 47].includes(seed) && ["A", "B"].includes(kind), "frozen initialization");
  return Array.from({length: N}, (_, i) => {
    if (kind === "B" && inactiveB.has(i)) return 0;
    const random = createHash("sha256").update(canonical([seed, i])).digest().readUInt16BE(0);
    const jitter = (random - 32768) / 524288;
    const category = Math.floor(i / C.d) % 4;
    return i < 288 && category >= 2 ? (category === 2 ? -1.125 : 1.125) + jitter : jitter;
  });
}

function objectiveB(params, batch, {grad = false, plan = false, activeOnly = false} = {}) {
  validateParams(params);
  assert([...inactiveB].every(index => params[index] === 0), "inactive B weights must stay fixed");
  const sizes = new Map(), cost = costZero(), derivative = new Float64Array(N);
  for (const {query} of batch) sizes.set(query.g, (sizes.get(query.g) ?? 0) + 1);
  let mass = 0, loss = 0, labeled = 0;
  for (const {query, rows, structure} of batch) {
    if (query.y === null) continue;
    assert(rows.length <= caps.support, "support cap");
    const tape = countTape(grad, plan);
    const actual = relationGraph(params, query, rows, structure, grad, tape, {activeOnly});
    addCost(cost, tape.cost);
    const share = 1 / sizes.get(query.g);
    mass += share;
    loss += actual.loss * share;
    if (grad && !plan) for (let i = 0; i < N; i++) derivative[i] += share * actual.grad[i];
    labeled++;
  }
  assert(mass > 0, "no labeled queries");
  cost.fBasic += 3 * labeled + 4;
  cost.fMAC += N;
  if (grad) { cost.bMAC += labeled * N; cost.bBasic += 3 * N; }
  if (plan) return {cost, work: work(cost)};
  const regularizer = params.reduce((sum, value) => sum + value * value, 0);
  const gradient = grad ? Array.from(derivative, (v, i) => v / mass + C.l2 * params[i] / N) : null;
  if (grad) assert([...inactiveB].every(index => gradient[index] === 0), "inactive B gradient");
  return {cost, work: work(cost), loss: loss / mass + C.l2 * regularizer / (2 * N), grad: gradient};
}

function sealWorkBudget(inputIdentity, baselineBatch, candidateBatch, seed, {activeOnly = false} = {}) {
  assert(/^[0-9a-f]{64}$/.test(inputIdentity), "frozen input binding");
  assert(baselineBatch.length === candidateBatch.length && baselineBatch.length > 0, "matched batch");
  for (let index = 0; index < baselineBatch.length; index++) {
    const reference = baselineBatch[index], {query, rows} = candidateBatch[index];
    assert(rows.every(row => row.rho === 1 && row.importance === 1 && row.g === row.cluster),
      "common uniform evidence");
    const support = rows.map(({x, y, g}) => ({x, y, g}));
    assert.equal(canonical(reference), canonical({...query, support}), "candidate uses different evidence");
  }
  const frozenA = JSON.parse(canonical(baselineBatch)), frozenB = JSON.parse(canonical(candidateBatch));
  const archA = layout("ER", C.H);
  const a = budgetPlan(archA, frozenA);
  const initialized = initialize(seed, "B");
  const forward = objectiveB(initialized, frozenB, {plan: true, activeOnly});
  const backward = objectiveB(initialized, frozenB, {grad: true, plan: true, activeOnly});
  const b = {F: forward.work, G: backward.work, forward: forward.cost, gradient: backward.cost};
  const reference = caps.gradient * (a.F + a.G);
  assert(Number.isSafeInteger(reference), "budget range");
  const limits = [reference / 4, reference / 2, reference];
  const binding = createHash("sha256").update(canonical({schema: "rtm/frozen-budget/1",
    inputIdentity, seed, frozenA, frozenB, a, b, limits, ...(activeOnly ? {activeOnly} : {})})).digest("hex");
  return {binding, ...JSON.parse(canonical({a, b, limits})), meter(kind, index) {
    assert(["A", "B"].includes(kind) && Number.isInteger(index) && index >= 0 && index < limits.length, "budget selector");
    const selected = kind === "A" ? a : b;
    return new WorkBudget(limits[index], {...selected}, {maxGradient: caps.gradient, maxForward: caps.forward});
  }, evaluate(kind, params, grad) {
    assert(["A", "B"].includes(kind) && typeof grad === "boolean", "sealed evaluator");
    const result = kind === "A" ? objective(archA, params, frozenA, {grad})
      : objectiveB(params, frozenB, {grad, activeOnly});
    assert.equal(result.work, (kind === "A" ? a : b)[grad ? "G" : "F"], "planned and metered work differ");
    return result;
  }};
}

function run() {
  const tests = [], metrics = {};
  const test = (name, body) => { body(); tests.push(name); };
  const p = initialize(11, "B");
  const rows = [synthetic("a", 0), synthetic("b", 1), synthetic("c", 0, {y: 4})];
  const state = evolve({next: 1, slots: []}, observations(p, rows).z);
  const candidate = [{query: {x: rows[0].x, y: 0, g: "evaluation", p0: Array(5).fill(.2)},
    rows, structure: {next: state.next, slots: state.slots}}];
  const reference = candidate.map(({query, rows}) => ({...query, support: rows.map(({x, y, g}) => ({x, y, g}))}));
  const seal = sealWorkBudget("a".repeat(64), reference, candidate, 11);
  test("frozen trainable layout leaves all reserved B positions at zero", () => {
    assert.equal(N, 19002);
    assert.equal(N - inactiveB.size, 18687);
    assert.deepEqual(initialize(11, "B"), p);
    assert.notDeepEqual(initialize(23, "B"), p);
    assert.equal(seal.a.F > 0 && seal.b.F > 0, true);
  });
  test("B planner and metered forward/backward count the same operations", () => {
    const F = objectiveB(p, candidate);
    const G = objectiveB(p, candidate, {grad: true});
    assert.deepEqual(F.cost, seal.b.forward);
    assert.deepEqual(G.cost, seal.b.gradient);
    assert.equal(F.loss, G.loss);
    assert(G.grad.every(Number.isFinite));
    // Independent central difference on fixed membership; no optimizer step.
    for (const i of [0, 25, 5249, 18001, 18999]) {
      const a = p.slice(), b = p.slice(), h = 1e-5;
      assert(!inactiveB.has(i));
      a[i] += h; b[i] -= h;
      assert(Math.abs((objectiveB(a, candidate).loss - objectiveB(b, candidate).loss) / (2 * h)
        - G.grad[i]) < 1e-7);
    }
    metrics.A = {forward: seal.a.F, backward: seal.a.G};
    metrics.B = {forward: seal.b.F, backward: seal.b.G};
  });
  test("different training evidence or a different claimed group weight fails", () => {
    const changed = [{...reference[0], support: reference[0].support.slice(1)}];
    assert.throws(() => sealWorkBudget("a".repeat(64), changed, candidate, 11), /different evidence/);
    const nonuniform = [{...candidate[0], rows: rows.map(row => ({...row, rho: .5}))}];
    assert.throws(() => sealWorkBudget("a".repeat(64), reference, nonuniform, 11), /uniform evidence/);
    assert.notEqual(seal.binding, sealWorkBudget("b".repeat(64), reference, candidate, 11).binding);
  });
  test("same budget caps both arms and refuses unpaid evaluations", () => {
    const am = seal.meter("A", 0), bm = seal.meter("B", 0);
    assert.equal(am.cap, bm.cap);
    for (const meter of [am, bm]) {
      while (meter.reserve(false)) {}
      assert(meter.used <= meter.cap && !meter.reserve(false));
    }
    const tight = new WorkBudget(seal.b.F, seal.b);
    assert(tight.reserve(false) && !tight.reserve(false) && !tight.reserve(true));
  });
  test("sealed inputs and meter prices survive caller mutation", () => {
    const frozen = sealWorkBudget("a".repeat(64), reference, candidate, 11);
    const before = frozen.evaluate("B", p, false).loss;
    const cap = frozen.meter("B", 0).cap;
    frozen.limits[0] = 0;
    frozen.b.F = 1;
    const changed = candidate[0].query.y;
    candidate[0].query.y = 2;
    try {
      assert.equal(frozen.evaluate("B", p, false).loss, before);
      assert.equal(frozen.meter("B", 0).cap, cap);
      assert.equal(frozen.meter("B", 0).plan.F, seal.b.F);
    } finally {
      candidate[0].query.y = changed;
    }
  });
  return {passed: tests.length, tests, metrics};
}

export {initialize, objectiveB, sealWorkBudget};
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(run(), null, 2));
}
