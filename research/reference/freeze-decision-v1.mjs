import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {sealEvaluation} from "./math-parallel-pilot-v0.14.mjs";
import {caps} from "./freeze-input-v1.mjs";

const Q = 65536n;
const dyadicOne = 1n << 1074n;
const weightScale = Array.from({length: caps.callsPerGroup}, (_, i) => BigInt(i + 1))
  .reduce((a, b) => a * b, 1n);
const view = new DataView(new ArrayBuffer(8));

function dyadic(p) {
  view.setFloat64(0, p);
  const bits = view.getBigUint64(0);
  const exponent = bits >> 52n & 2047n;
  const mantissa = bits & ((1n << 52n) - 1n);
  return exponent === 0n ? mantissa : ((1n << 52n) + mantissa) << (exponent - 1n);
}

// Normalize the actual binary64 bits, then apportion integer mass deterministically.
function quantize(p) {
  assert(Array.isArray(p) && p.length === 5 && p.every(x => Number.isFinite(x) && x >= 0 && x <= 1),
    "invalid forecast");
  const parts = p.map(dyadic);
  const total = parts.reduce((a, b) => a + b, 0n);
  assert(total > 0n && (total - dyadicOne) * 1_000_000_000_000n <= dyadicOne
    && (dyadicOne - total) * 1_000_000_000_000n <= dyadicOne, "probability mass");
  const counts = parts.map(x => (x * Q) / total);
  const ranking = parts.map((x, i) => ({i, r: x * Q % total}))
    .sort((a, b) => a.r > b.r ? -1 : a.r < b.r ? 1 : a.i - b.i);
  const unassigned = Number(Q - counts.reduce((a, b) => a + b, 0n));
  for (const {i} of ranking.slice(0, unassigned)) counts[i]++;
  return counts;
}

function brier(counts, y) {
  return counts.reduce((loss, p, k) => loss + (p - (k === y ? Q : 0n)) ** 2n, 0n);
}

function ceilLog2(n) {
  let power = 1n, e = 0n;
  while (power < n) { power *= 2n; e++; }
  return e;
}

function aboveRadius(gap, denominator, groups, factor, logCap) {
  return gap > 0n && gap * gap * 2n * groups > factor * logCap * denominator * denominator;
}

function candidateScore(groups, comparisons, minimumConfidence = 60n) {
  const G = BigInt(groups.length), totalWeight = G * weightScale;
  let gain = 0n, accepted = 0n, possibleErrors = 0n;
  const logCap = ceilLog2(60n * BigInt(comparisons)); // ln(3K/.05) <= ceil(log2(60K)).
  for (const group of groups) {
    const weight = weightScale / BigInt(group.length);
    for (const {baseline, candidate, y, eligible} of group) {
      const differences = baseline.map((_, k) => brier(baseline, k) - brier(candidate, k));
      const minimum = differences.reduce((a, b) => a < b ? a : b);
      gain += weight * (y === null ? minimum : differences[y]);
      const top = candidate.reduce((best, p, k) => p > candidate[best] ? k : best, 0);
      if (eligible && 100n * candidate[top] >= minimumConfidence * Q) {
        accepted += weight;
        if (y === null || y !== top) possibleErrors += weight;
      }
    }
  }
  const gainDenominator = totalWeight * Q * Q;
  const passesGain = aboveRadius(100n * gain - gainDenominator, 100n * gainDenominator, G, 16n, logCap);
  const passesCoverage = aboveRadius(4n * accepted - totalWeight, 4n * totalWeight, G, 1n, logCap);
  const passesRisk = aboveRadius(accepted - 10n * possibleErrors, totalWeight, G, 121n, logCap);
  return {gain: gain.toString(), gainDenominator: gainDenominator.toString(),
    accepted: accepted.toString(), possibleErrors: possibleErrors.toString(), totalWeight: totalWeight.toString(),
    logCap: Number(logCap), passesGain, passesCoverage, passesRisk, certified: passesGain && passesCoverage && passesRisk};
}

function sealDecision(plan, admission) {
  assert(plan.alpha === .05 && plan.minGain === .01 && plan.candidates.length <= caps.comparisons
    && plan.holdoutGroups.length <= caps.heldoutGroups
    && plan.holdoutGroups.every(g => g.queries.length <= caps.callsPerGroup), "frozen decision limits");
  const validation = sealEvaluation(plan);
  const confidence = new Map();
  if (plan.actionConfidencePercent !== undefined) {
    const thresholds = plan.actionConfidencePercent;
    assert(thresholds && typeof thresholds === "object" && !Array.isArray(thresholds), "action confidence map");
    for (const [id, percent] of Object.entries(thresholds)) {
      assert(plan.candidates.some(candidate => candidate.id === id) && [60, 90].includes(percent),
        "unregistered candidate or action confidence");
      confidence.set(id, percent);
    }
  }
  const groups = plan.holdoutGroups.map(group => group.queries.map(({id, baseline}) => ({id, baseline: quantize(baseline)})));
  const candidates = plan.candidates.map(candidate => ({id: candidate.id,
    forecasts: new Map(candidate.forecasts.map(({id, p}) => [id, quantize(p)]))}));
  const ids = new Set(groups.flat().map(query => query.id));
  const ready = new Map();
  for (const item of admission) {
    const {id, knownGroups, totalGroups, completeScope} = item;
    assert(ids.has(id) && !ready.has(id) && Number.isInteger(knownGroups) && Number.isInteger(totalGroups)
      && 0 <= knownGroups && knownGroups <= totalGroups && totalGroups <= caps.support
      && typeof completeScope === "boolean", "sealed support summary");
    ready.set(id, completeScope && knownGroups >= 2 && 4 * knownGroups >= 3 * totalGroups);
  }
  assert.equal(ready.size, ids.size, "missing sealed support summary");
  const identity = {
    protocol: "rtm/freeze-decision/1", input: validation.binding, admission: [...ready].sort(),
  };
  if (confidence.size) identity.actionConfidencePercent = Object.fromEntries(confidence);
  const binding = createHash("sha256").update(canonical(identity)).digest("hex");
  return {binding, evaluate(labels) {
    validation.evaluate(labels); // Reuse complete-label admission and one-use state.
    const outcome = new Map(labels.map(({id, y}) => [id, y]));
    const results = candidates.map(candidate => ({id: candidate.id, ...candidateScore(
      groups.map(group => group.map(({id, baseline}) => ({baseline,
        candidate: candidate.forecasts.get(id), eligible: ready.get(id), y: outcome.get(id)}))),
      candidates.length, BigInt(confidence.get(candidate.id) ?? 60),
    )}));
    const selected = results.filter(result => result.certified).sort((a, b) => {
      const ga = BigInt(a.gain), gb = BigInt(b.gain);
      return ga === gb ? (a.id < b.id ? -1 : Number(a.id > b.id)) : ga > gb ? -1 : 1;
    })[0]?.id ?? null;
    return {binding, groups: groups.length, results, selected};
  }};
}

function run() {
  const tests = [], metrics = {};
  const test = (name, fn) => { fn(); tests.push(name); };
  const uniform = [.2, .2, .2, .2, .2], strong = [.8, .05, .05, .05, .05];
  test("integer simplex conserves mass with deterministic category ties", () => {
    assert.deepEqual(quantize(uniform), [13108n, 13107n, 13107n, 13107n, 13107n]);
    for (const p of [strong, [1, 0, 0, 0, 0], [.99, .0025, .0025, .0025, .0025]]) {
      const counts = quantize(p);
      assert.equal(counts.reduce((a, b) => a + b), Q);
      counts.forEach((x, k) => assert(Math.abs(Number(x) / Number(Q) - p[k]) <= 1 / Number(Q)));
    }
    assert.throws(() => quantize([.1, .2, .2, .2, .2]), /probability mass/);
  });
  test("the exact squared boundary rejects ties without using sqrt", () => {
    assert(!aboveRadius(2n, 8n, 8n, 1n, 1n)); // .25 = sqrt(1/16)
    assert(aboveRadius(3n, 8n, 8n, 1n, 1n));
    assert(!aboveRadius(-3n, 8n, 8n, 1n, 1n));
    for (let k = 1n; k <= 8n; k++) assert(2n ** ceilLog2(60n * k) >= 60n * k);
  });
  const row = {baseline: quantize(uniform), candidate: quantize(strong), y: 0, eligible: true};
  test("every missing label completion dominates its exact worst-case gain", () => {
    const missing = BigInt(candidateScore([[{...row, y: null}]], 1).gain);
    const complete = uniform.map((_, y) => candidateScore([[{...row, y}]], 1));
    assert(complete.some(x => BigInt(x.gain) === missing));
    assert(complete.every(x => BigInt(x.gain) >= missing));
    const summary = candidateScore([[row], [{...row, y: null}]], 1);
    assert.equal(BigInt(summary.possibleErrors) * 2n, BigInt(summary.accepted));
  });
  test("finite cohorts distinguish a strong fixed candidate from risk and no-coverage cases", () => {
    const samples = Array.from({length: 16384}, () => [row]);
    const good = candidateScore(samples, 8);
    assert(good.certified);
    assert(!candidateScore(samples.map(([x]) => [{...x, y: null}]), 8).certified);
    assert(!candidateScore(samples.map(([x]) => [{...x, eligible: false}]), 8).passesCoverage);
    metrics.certifiedStrongFixture = good.certified;
    metrics.logUpperForEightCandidates = good.logCap;
  });
  test("the persisted evaluation interface is sealed and one-use", () => {
    const plan = {searchGroups: ["search"], alpha: .05, minGain: .01,
      holdoutGroups: [{id: "final", queries: [{id: "q", baseline: uniform}]}],
      candidates: [{id: "only", forecasts: [{id: "q", p: strong}]}]};
    const proof = [{id: "q", totalGroups: 4, knownGroups: 3, completeScope: true}];
    const sealed = sealDecision(plan, proof);
    plan.candidates[0].forecasts[0].p = uniform;
    const received = sealed.evaluate([{id: "q", y: 0}]);
    assert(BigInt(received.results[0].gain) > 0n);
    assert.throws(() => sealed.evaluate([{id: "q", y: 0}]), /already opened/);
  });
  test("a sealed action confidence changes acceptance without changing probability gain", () => {
    const plan = {searchGroups: ["search"], alpha: .05, minGain: .01,
      holdoutGroups: [{id: "final", queries: [{id: "q", baseline: uniform}]}],
      candidates: [{id: "candidate", forecasts: [{id: "q", p: strong}]}]};
    const proof = [{id: "q", totalGroups: 4, knownGroups: 4, completeScope: true}];
    const defaultPolicy = sealDecision(plan, proof);
    const thresholds = {candidate: 90};
    const selectivePolicy = sealDecision({...plan, actionConfidencePercent: thresholds}, proof);
    assert.notEqual(defaultPolicy.binding, selectivePolicy.binding);
    thresholds.candidate = 60;
    const labels = [{id: "q", y: 0}];
    const [before, after] = [defaultPolicy, selectivePolicy].map(policy => policy.evaluate(labels).results[0]);
    assert.equal(before.gain, after.gain);
    assert.equal(before.accepted, before.totalWeight);
    assert.equal(after.accepted, "0");
    assert.throws(() => sealDecision({...plan, actionConfidencePercent: {unknown: 90}}, proof), /unregistered candidate/);
    assert.throws(() => sealDecision({...plan, actionConfidencePercent: {candidate: 70}}, proof), /action confidence/);
  });
  return {passed: tests.length, tests, metrics};
}

export {quantize, sealDecision};
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(run(), null, 2));
}
