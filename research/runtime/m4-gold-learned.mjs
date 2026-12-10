import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import {quantize} from "../reference/freeze-decision-v1.mjs";
import {calls, families, outcomeMasses, scenarioBits, size} from "../reference/freeze-environment-v1.mjs";
import {prepare, sha} from "./m4-gold-handoff.mjs";

const seeds = [11, 23, 47];
const read = path => JSON.parse(readFileSync(path, "utf8"));
const stateOf = x => x.reduce((n, category) => 2 * n + category - 2, 0);
const finalStates = Array.from({length: 512}, (_, i) => i).filter(i => families.final.includes(i >> 5));
const confidence = 90;
const includesEpisodic = variant => ["unit-prior", "qwen-memory", "linear-memory"].includes(variant);

function populationGaps({forecasts}) {
  const byFamily = Object.fromEntries(families.final.map(id => [id, {states: 0, sums: seeds.map(() => 0)}]));
  const heldCombination = {states: 0, sums: seeds.map(() => 0)}, otherInputs = {states: 0, sums: seeds.map(() => 0)};
  const tables = new Map(["unit", ...seeds.map(seed => `B-${seed}`)].map(id =>
    [id, forecasts[id].map(row => quantize(row).map(p => Number(p) / 65536))]));
  for (const family of families.final) for (let call = 0; call < calls; call++) for (let n = 0; n < 32; n++) {
    const bits = scenarioBits(family, "final", call, Array.from({length: 5}, (_, i) => n >> i & 1));
    const i = finalStates.indexOf(stateOf(bits.map(v => v + 2)));
    const q = outcomeMasses(bits);
    const excess = id => tables.get(id)[i].reduce((sum, p, j) => sum + (p - q[j]) ** 2, 0);
    const direct = excess("unit");
    const gaps = seeds.map(seed => excess(`B-${seed}`) - direct);
    const subset = bits[4] === 0 && bits[7] === 1 && bits[8] === 1 ? heldCombination : otherInputs;
    for (const entry of [byFamily[family], subset]) {
      entry.states++;
      gaps.forEach((gap, j) => entry.sums[j] += gap);
    }
  }
  const summary = ({states, sums}) => ({states, higherBrierBySeed: sums.map(total => total / states)});
  return {seeds, byFamily: Object.fromEntries(Object.entries(byFamily).map(([id, entry]) => [id, summary(entry)])),
    heldCombination: summary(heldCombination), otherInputs: summary(otherInputs)};
}

function comparePopulation(candidate, reference) {
  const differences = (a, b) => a.higherBrierBySeed.map((value, i) => value - b.higherBrierBySeed[i]);
  const byFamily = Object.fromEntries(families.final.map(id => [id, differences(candidate.byFamily[id], reference.byFamily[id])]));
  const overall = seeds.map((_, i) => Object.values(byFamily).reduce((sum, row) => sum + row[i], 0) / families.final.length);
  return {seeds, higherBrierVsQwenBySeed: overall, byFamily};
}

function submit(publicPath, forecastPath, output) {
  const bytes = readFileSync(publicPath, "utf8");
  const publicDigest = sha(bytes);
  const manifest = JSON.parse(bytes);
  assert(manifest.schema === "rtm/m4-public-holdout/1" && manifest.groups.length === size.final);
  const forecastBytes = readFileSync(forecastPath, "utf8");
  const {states, forecasts, searchGroups, support, schema, variant} = JSON.parse(forecastBytes);
  assert.equal(schema, "rtm/m4-learned-families/1");
  assert(variant === undefined || includesEpisodic(variant), "unknown learned forecast variant");
  const arms = [...seeds.flatMap(seed => [`A-${seed}`, `B-${seed}`,
    ...(seed === 23 && includesEpisodic(variant) ? ["B-23-episodic"] : [])]), "unit"];
  assert.deepEqual(states, finalStates);
  assert.deepEqual(Object.keys(forecasts), arms);
  assert.equal(searchGroups.length, size.search);
  assert.equal(new Set(searchGroups).size, size.search);
  const {totalGroups, knownGroups} = support;
  const stateRows = new Map(states.map((state, i) => [state, i]));
  const predictions = Object.fromEntries(arms.map(id => [id, []]));
  const admission = [];
  const holdoutGroups = manifest.groups.map(group => {
    assert.equal(group.queries.length, calls);
    const queries = group.queries.map(({id, x}) => {
      assert(x.length === 9 && x.every(category => category === 2 || category === 3), "complete public scope");
      const i = stateRows.get(stateOf(x));
      assert(i !== undefined, "forecast missing for a public input");
      admission.push({id, totalGroups, knownGroups, completeScope: true});
      for (const arm of arms) predictions[arm].push({id, p: forecasts[arm][i]});
      return {id, baseline: forecasts.unit[i]};
    });
    return {id: group.id, queries};
  });
  const plan = {searchGroups, holdoutGroups, alpha: .05, minGain: .01,
    candidates: arms.map(id => ({id, forecasts: predictions[id]})),
    actionConfidencePercent: Object.fromEntries(arms.map(id => [id, confidence]))};
  writeFileSync(output, JSON.stringify({publicDigest, plan, support: admission}), {flag: "wx"});
  return {publicDigest, forecastDigest: sha(forecastBytes), queries: admission.length};
}

function rehearse(forecastPath, checkPath) {
  const started = performance.now();
  const directory = mkdtempSync(join(tmpdir(), "rtm-m4-learned-"));
  const evaluator = join(directory, "evaluator"), publicPath = join(directory, "manifest.json"), submission = join(directory, "submission.json");
  function run(script, args) {
    const remaining = Math.floor(240_000 - (performance.now() - started));
    assert(remaining > 0, "learned handoff time cap");
    const call = spawnSync(process.execPath, [fileURLToPath(new URL(script, import.meta.url)), ...args],
      {encoding: "utf8", timeout: remaining});
    if (call.error) throw call.error;
    assert.equal(call.status, 0, call.stderr);
    return JSON.parse(call.stdout);
  }
  try {
    const archived = read(forecastPath);
    const unitPrior = includesEpisodic(archived.variant);
    const bridge = archived.variant === "qwen-memory" ? archived.bridge : undefined;
    const linear = archived.variant === "linear-memory" ? archived.linear : undefined;
    const qwen = linear ? read(new URL("../results/rtm-autoresearch-137-forecasts.json", import.meta.url)) : undefined;
    const runId = linear ? "138" : bridge ? "137" : unitPrior ? "125" : "124";
    const readout = bridge ?? linear;
    let correctionPass = true;
    if (readout) {
      const original = read(new URL("../results/rtm-autoresearch-125-forecasts.json", import.meta.url));
      assert.equal(archived.fixtureDigest, original.fixtureDigest);
      assert.deepEqual(archived.work, original.work);
      assert.deepEqual(archived.forecasts.unit, original.forecasts.unit);
      assert.deepEqual(archived.searchGroups, original.searchGroups);
      assert(readout.zeroError >= 0 && readout.zeroError <= 1e-7);
      assert.equal(readout.trainStates, 224);
      assert.deepEqual(Object.keys(readout.training), Object.keys(archived.work));
      assert.deepEqual(Object.keys(readout.correction), Object.keys(archived.work));
      assert.deepEqual(Object.keys(readout.standaloneForecastErrors), Object.keys(archived.forecasts));
      assert(Object.values(readout.standaloneForecastErrors).every(error => error >= 0 && error <= 1e-8));
      correctionPass = Object.values(readout.correction).every(row => row.restoreError <= 1e-6 && row.restoreError >= 0)
        && seeds.some(seed => readout.correction[`B-${seed}`].wrongDelta > 1e-7);
    }
    if (bridge) {
      assert.equal(archived.device, "cuda");
      assert.equal(bridge.gpu, "NVIDIA GB10");
      assert.equal(bridge.precision, "float32");
      assert(bridge.seconds <= 900);
      assert.equal(bridge.epochs, 2);
      assert.equal(bridge.shuffleSeed, 13701);
      const costs = Object.values(bridge.training);
      assert(costs.every(row => row.parameters === 66625 && row.forwards === 56 && row.backwards === 56
        && row.paddedTokens === costs[0].paddedTokens && row.paddedTokens > 0
        && row.projectionNorm >= 0 && row.projectionNorm <= 0.125 && row.loss.length === 56));
    }
    if (linear) {
      assert.deepEqual(linear.correctionSource, qwen.bridge.correctionSource);
      assert.equal(archived.device, "cpu");
      assert.equal(linear.precision, "float64");
      assert.equal(linear.penalty, 0.001);
      assert.equal(linear.maxIterations, 128);
      assert(linear.seconds > 0 && linear.seconds <= 30);
      assert(Object.values(linear.training).every(row => row.finalLoss <= row.initialLoss
        && row.maxGradient >= 0 && row.maxGradient <= 1e-6 && row.iterations >= 0
        && row.iterations <= linear.maxIterations && row.evaluations >= row.iterations));
    }
    assert.deepEqual(archived.support, {totalGroups: 8, knownGroups: 6});
    const {publicDigest, commitment} = prepare(evaluator, publicPath, i => sha(`rtm/m4-gold-rehearsal/${runId}/${i}`));
    const published = run("./m4-gold-learned.mjs", ["submit", publicPath, forecastPath, submission]);
    assert.equal(published.publicDigest, publicDigest);
    assert.equal(published.queries, size.final * calls);
    const receipt = run("./m4-gold-handoff.mjs", ["score", evaluator, publicPath, submission]);
    assert.equal(receipt.groups, size.final);
    const scored = new Map(receipt.results.map(row => [row.id, row]));
    const denominator = BigInt(scored.get("unit").gainDenominator);
    assert.equal(scored.get("unit").gain, "0");
    assert(receipt.results.every(row => BigInt(row.gainDenominator) === denominator));
    const paired = seeds.map(seed => {
      const reference = scored.get(`A-${seed}`), candidate = scored.get(`B-${seed}`);
      return {seed, gainVsUnit: candidate.gain, gainVsA: (BigInt(candidate.gain) - BigInt(reference.gain)).toString(),
        certified: candidate.certified};
    });
    const median = key => paired.map(row => BigInt(row[key])).sort((a, b) => a < b ? -1 : Number(a > b))[1];
    const gainVsEpisodic = unitPrior ? BigInt(scored.get("B-23").gain) - BigInt(scored.get("B-23-episodic").gain) : null;
    const keepB = correctionPass && 100n * median("gainVsUnit") >= denominator && 100n * median("gainVsA") >= denominator
      && paired.filter(row => row.certified).length >= 2 && (gainVsEpisodic === null || 200n * gainVsEpisodic >= denominator);
    const postHocPopulation = populationGaps(archived);
    const report = {run: runId, ...published, commitment, confidence, keepB, paired,
      ...(readout ? {correctionPass} : {}),
      ...(gainVsEpisodic === null ? {} : {gainVsEpisodic: gainVsEpisodic.toString()}), receipt, postHocPopulation};
    if (linear) report.postHocQwenDifference = comparePopulation(postHocPopulation, populationGaps(qwen));
    const output = JSON.stringify(report, null, 2) + "\n";
    if (checkPath) assert.equal(output, readFileSync(checkPath, "utf8"));
    else process.stdout.write(output);
  } finally {
    rmSync(directory, {recursive: true, force: true});
  }
}

const [mode, first, second, third, ...extra] = process.argv.slice(2);
if (mode === "submit" && first && second && third && extra.length === 0) {
  console.log(JSON.stringify(submit(first, second, third)));
} else if (mode === "rehearse" && first && extra.length === 0 && (!second || second === "--verify" && third)) {
  rehearse(first, third);
} else {
  throw new Error("usage: m4-gold-learned.mjs submit PUBLIC_MANIFEST FORECASTS SUBMISSION | rehearse FORECASTS [--verify REPORT]");
}
