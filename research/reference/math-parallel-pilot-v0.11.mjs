// M3 pilot 011: dependency risk and actual neural revision diagnostics.
// Constructed fixtures only: no fitted model, benchmark, or population guarantee.
import {pathToFileURL} from "node:url";
import * as E from "./evidence-contract-v0.2.mjs";
import * as M from "./math-backward-v0.2.mjs";
import * as A from "./math-admission-v0.2.mjs";
import * as W from "./math-parallel-pilot-v0.7.mjs";
import * as D from "./math-parallel-pilot-v0.8.mjs";
import * as L from "./math-parallel-pilot-v0.10.mjs";
import * as S from "./math-memory-sensitivity-v0.11.mjs";
import {NeuralRevisionTrial, validateStructure} from "./math-revision-trial-v0.11.mjs";

const check = (value, message) => { if (!value) throw Error(message); };
const same = (a, b) => E.canonical(a) === E.canonical(b);
const copy = value => JSON.parse(E.canonical(value));
const key = ref => E.canonical([ref.namespace, ref.id]);
const cmp = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const tv = (a, b) => a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0) / 2;

function rawIdentity(row) {
  return row ? {
    revision: row.revision, capture: row.capture, cluster: row.cluster,
    g: row.g, x: row.x, y: row.y, rho: row.rho, importance: row.importance,
  } : null;
}

function effectiveIdentity(row) {
  // Revision renaming preserves real-arithmetic terms. Its binary64 summation
  // order is tracked separately below, because their addition is not exact.
  return row && row.w > 0 ? {x: row.x, y: row.y, w: row.w} : null;
}

/**
 * Conservative dependence under fixed parameters, vocabulary and query inputs.
 * Input rows must already belong to the same authorized admission contract.
 * This function authenticates neither real-world sources nor semantic scope.
 * Cluster closure is computed BEFORE filtering zero weights/unknown features.
 */
function dependencyClosure(beforeRows, afterRows, mode, probes, structures = {}) {
  check(["A", "B", "dynamicB"].includes(mode), "dependency mode");
  check(Array.isArray(probes) && probes.length <= M.C.cap, "probe cap");
  const before = W.budgetRows(beforeRows).rows, after = W.budgetRows(afterRows).rows;
  const old = new Map(before.map(row => [row.capture, row]));
  const next = new Map(after.map(row => [row.capture, row]));
  const captures = [...new Set([...old.keys(), ...next.keys()])].sort(cmp);
  const changedCaptures = captures.filter(id => !same(rawIdentity(old.get(id)), rawIdentity(next.get(id))));
  const clusterSet = new Set(changedCaptures.flatMap(id => [old.get(id)?.cluster, next.get(id)?.cluster]).filter(Boolean));
  const clusterClosure = captures.filter(id => clusterSet.has(old.get(id)?.cluster) || clusterSet.has(next.get(id)?.cluster));
  const effectiveChanges = captures.filter(id => !same(effectiveIdentity(old.get(id)), effectiveIdentity(next.get(id))));
  check(effectiveChanges.every(id => clusterClosure.includes(id)), "normalization closure incomplete");
  const arithmeticOrderChanged = !same(before.map(row => row.capture), after.map(row => row.capture));
  let structureChanged = false;
  if (mode === "dynamicB") {
    check(structures.before && structures.after, "dynamic structures required");
    // Full identity changes are deliberately conservative: a permutation or ID
    // change may be a false positive, but cannot silently remove a risk edge.
    structureChanged = !same(structures.before, structures.after);
  }
  const pairIndices = [];
  if (mode === "A") {
    let index = 0;
    for (let j = 0; j < M.C.J; j++) for (let k = j + 1; k < M.C.J; k++, index++) {
      if ((arithmeticOrderChanged ? captures : effectiveChanges).some(id => [old.get(id), next.get(id)].some(row => row && row.w > 0 && row.x[j] >= 2 && row.x[k] >= 2))) pairIndices.push(index);
    }
  }
  const episodicRisk = effectiveChanges.length > 0 || arithmeticOrderChanged;
  const relationRisk = mode === "A" ? pairIndices.length > 0 : mode === "B" ? episodicRisk :
    structureChanged || arithmeticOrderChanged || effectiveChanges.some(id => [old.get(id), next.get(id)].some(row => row && row.w > 0 && row.x.every(x => x >= 2)));
  const seen = new Set();
  const queryRisk = probes.map(probe => {
    check(typeof probe.id === "string" && !seen.has(probe.id), "probe identity"); seen.add(probe.id);
    check(probe.query?.y === null && Array.isArray(probe.query.x) && probe.query.x.length === M.C.J && probe.query.x.every((x, j) => Number.isInteger(x) && x >= 0 && x < M.C.V[j]), "probe query");
    check(["target", "protected"].includes(probe.role), "objective role");
    const ready = probe.query.x.every(x => x >= 2);
    return {id: probe.id, objectiveRole: probe.role, ready, dependencyRisk: ready && (episodicRisk || relationRisk)};
  });
  return {
    changedCaptures, changedClusters: [...clusterSet].sort(cmp), clusterClosure,
    effectiveChanges, arithmeticOrderChanged, episodicRisk, relationRisk, structureChanged,
    relationWriteScope: !relationRisk ? [] : mode === "A" ? pairIndices : "all_slots_conservatively",
    queryRisk,
    interpretation: "Possible computational influence; protected obligations may overlap. No semantic or causal affectedness claim.",
  };
}

/** Fixed, manually specified ledger fixture, not a data generator. */
function fixture() {
  const ledger = new A.MathLedger(), R = id => ({namespace: "r", id}), Q = id => ({namespace: "s", id});
  const descriptor = {operation: "convert", inputUnit: "m", outputUnit: "cm", protocol: "rpc", schemaClass: "scalar"};
  const auxiliary = {operation: "translate", inputUnit: "kg", outputUnit: "g", protocol: "http", schemaClass: "vector"};
  for (const [id, value] of [["source", descriptor], ["target", descriptor], ["aux", auxiliary]]) {
    ledger.descriptor("r", id, 0, {toolNamespace: "tools", tool: id, version: "1", environment: "lab", descriptor: value});
  }
  ledger.policy("r", "policy", 0, {allowedOperations: ["convert", "translate"]});
  ledger.prior("r", "prior", 0, Array(5).fill(.2));
  const train = ["a00", "a11", "a01", "a10", "duplicate", "partial-row", "aux"];
  const validation = ["target-probe", "protected-probe", "missing-probe"], test = ["historical", "current"];
  ledger.manifest("r", "manifest", 0, {train: train.map(Q), vocabFit: train.map(Q), validation: validation.map(Q), test: test.map(Q)});
  const declarations = [...train, ...validation, ...test].map(id => ({capture: Q(id), cluster: id === "duplicate" ? "a01" : id, rho: id === "partial-row" ? .5 : 1}));
  const policy = new W.FrozenEvidencePolicy(ledger, R("manifest"), R("vocab"), declarations, "uniform");
  const context = (a, n) => ({auth: a ? "invalid" : "valid", network: n === null ? null : n ? "offline" : "online", inputBand: a ? "large" : "small", actionShape: n ? "two" : "one"});
  const capture = (id, at, descriptorId, a, n, decision) => ledger.capture("s", id, at, {
    manifestRef: R("manifest"), descriptorRef: R(descriptorId), context: context(a, n), group: id, episode: "episode-" + id, decision,
  });
  const observe = (id, revision, at, status) => ledger.observe("s", id, revision, at, {observedAt: at, validFrom: 0, validTo: null, status});
  for (const [id, a, n, d] of [["a00", 0, 0, "source"], ["a11", 1, 1, "source"], ["a01", 0, 1, "source"], ["a10", 1, 0, "source"], ["duplicate", 0, 1, "source"], ["partial-row", 1, null, "source"], ["aux", 1, 1, "aux"]]) capture(id, 1, d, a, n, null);
  for (const [id, status] of [["a00", "OK"], ["a11", "OTHER_ERROR"], ["a01", "OK"], ["a10", "OTHER_ERROR"], ["duplicate", "OK"], ["partial-row", null], ["aux", "OK"]]) observe(id, id + "r1", 2, status);
  ledger.vocabulary("r", "vocab", 3, R("manifest"));
  const decision = {policyRef: R("policy"), priorRef: R("prior"), vocabRef: R("vocab"), supportRefs: []};
  const probe = (id, at, a, n) => { capture(id, at, "target", a, n, decision); return Q(id); };
  probe("target-probe", 4, 0, 0); probe("protected-probe", 4, 1, 1); probe("missing-probe", 4, 0, 1); probe("historical", 4, 0, 0);
  const probes = [
    {ref: Q("target-probe"), role: "target", w: 1},
    {ref: Q("protected-probe"), role: "protected", w: 1},
    {ref: Q("missing-probe"), role: "target", w: 1},
  ];
  const params = D.theta();
  const options = {ledger, policy, vocabRef: R("vocab"), descriptorRef: R("source"), params, probes, mode: "revise", config: {lambda: .001, retain: 0, minGain: .0001}};
  const correct = () => ledger.correct("s", "a00", "a00r1", "a00r2", 5, {status: "OTHER_ERROR"}, "constructed correction");
  const labels = (statuses = ["OK", "OTHER_ERROR", null], at = 6) => validation.forEach((id, i) => observe(id, id + "-label", at, statuses[i]));
  return {ledger, R, Q, policy, observe, probe, options, correct, labels};
}

function mergedStructure(params, rows, baseline) {
  const members = D.observations(params, rows).z.map(row => row.id);
  return members.length ? {next: baseline.next + 1, slots: [{id: baseline.next, members}]} : {next: baseline.next, slots: []};
}

function run() {
  const sensitivity = S.run(), tests = sensitivity.tests.map(test => ({...test, name: "head: " + test.name}));
  const metrics = {sensitivity: sensitivity.metrics};
  const test = (name, body) => { try { body(); tests.push({name, status: "PASS"}); } catch (error) { tests.push({name, status: "FAIL", error: String(error.stack ?? error)}); } };
  const rejects = body => { let caught = false; try { body(); } catch { caught = true; } check(caught, "expected rejection"); };
  const params = D.theta(), a = D.synthetic("a", 0), b = D.synthetic("b", 1, {y: 4});
  const query = {x: a.x, y: null, p0: Array(5).fill(.2)};
  const probes = [{id: "near", role: "target", query}, {id: "far", role: "protected", query: {...query, x: b.x}}, {id: "unknown", role: "protected", query: {...query, x: [0, ...a.x.slice(1)]}}];
  const rows = [a, b], corrected = [{...a, y: 4}, b];
  const structure = {next: 3, slots: [{id: 1, members: ["a"]}, {id: 2, members: ["b"]}]};

  test("zero-reliability removal reaches positive siblings through cluster normalization", () => {
    const zero = D.synthetic("zero", 0, {w: 0, g: "a"});
    const before = [a, zero, b], after = [a, b];
    const closure = dependencyClosure(before, after, "A", probes);
    check(same(closure.changedCaptures, ["zero"]) && same(closure.clusterClosure, ["a", "zero"]) && same(closure.effectiveChanges, ["a"]), "closure");
    const oldWeight = W.budgetRows(before).rows.find(row => row.capture === "a").w;
    const newWeight = W.budgetRows(after).rows.find(row => row.capture === "a").w;
    const drift = tv(W.weightedForward(params, query, before, "A", false).p, W.weightedForward(params, query, after, "A", false).p);
    check(oldWeight === .5 && newWeight === 1 && drift > 0, "indirect contribution");
    metrics.zeroReliability = {oldWeight, newWeight, observedTV: drift, closure};
  });

  test("one corrected row can change every ready probe in actual A/static-B/dynamic-B", () => {
    metrics.denseCorrection = {};
    for (const mode of ["A", "B", "dynamicB"]) {
      const closure = dependencyClosure(rows, corrected, mode, probes, {before: structure, after: structure});
      const forward = (q, rs) => mode === "dynamicB" ? D.relationGraph(params, q, rs, structure, false) : W.weightedForward(params, q, rs, mode, false);
      const comparisons = probes.map(probe => ({id: probe.id, ...S.memoryCertificate(params, probe.query, forward(probe.query, rows), forward(probe.query, corrected))}));
      check(comparisons[0].observedTV > 0 && comparisons[1].observedTV > 0 && comparisons[2].observedTV === 0, "dense versus disabled read");
      check(same(closure.queryRisk.map(q => q.dependencyRisk), [true, true, false]), "risk/protection overlap");
      metrics.denseCorrection[mode] = {closure, comparisons};
    }
    const old = D.relationGraph(params, query, rows, structure, false), next = D.relationGraph(params, query, corrected, structure, false);
    check(!same(old.state[0], next.state[0]) && same(old.state.slice(1), next.state.slice(1)), "only owning relation slot changes");
  });

  test("unknown-feature row still has E influence and can renormalize an eligible R sibling", () => {
    const unknown = {...D.synthetic("unknown", 0, {g: "a"}), x: [0, ...a.x.slice(1)]};
    const closure = dependencyClosure([a, unknown], [a], "dynamicB", probes, {before: {next: 2, slots: [{id: 1, members: ["a"]}]}, after: {next: 2, slots: [{id: 1, members: ["a"]}]}});
    check(closure.effectiveChanges.includes("a") && closure.effectiveChanges.includes("unknown") && closure.episodicRisk && closure.relationRisk, "unknown normalization");
  });

  test("dependency risk does not imply nonzero output drift", () => {
    const nullHead = params.slice(); let offset = 0;
    for (const [name, length] of M.shapes) { if (name === "Wy") nullHead.fill(0, offset, offset + length); offset += length; }
    const old = W.weightedForward(nullHead, query, rows, "A", false), next = W.weightedForward(nullHead, query, corrected, "A", false);
    const certificate = S.memoryCertificate(nullHead, query, old, next);
    check(dependencyClosure(rows, corrected, "A", probes).queryRisk[0].dependencyRisk && certificate.memoryLInfinity > 0 && certificate.observedTV === 0 && certificate.endpointTVBound === 0, "head nullspace");
    metrics.riskWithoutDrift = certificate;
  });

  test("revision renaming that reorders sums remains numerical dependency risk", () => {
    const before = [D.synthetic("a", 0, {g: "group"}), D.synthetic("b", 1, {g: "group", y: 4}), D.synthetic("c", 1, {g: "group", fields: 4, y: 2})];
    const after = before.map(row => row.revision === "c" ? {...row, revision: "0"} : row);
    const closure = dependencyClosure(before, after, "A", probes);
    check(closure.effectiveChanges.length === 0 && closure.arithmeticOrderChanged && closure.queryRisk[0].dependencyRisk, "roundoff risk omitted");
    const old = W.weightedForward(params, query, before, "A", false), next = W.weightedForward(params, query, after, "A", false);
    metrics.reorderedSum = {effectiveTermsUnchanged: true, arithmeticOrderChanged: true, observedTV: tv(old.p, next.p), memoryDifference: Math.max(...old.mE.concat(old.mR).map((value, i) => Math.abs(value - next.mE.concat(next.mR)[i]))) };
    // Whether rounding is visible at the output can vary across JS runtimes.
  });

  test("structure identity and exact current-revision coverage are checked before graph execution", () => {
    validateStructure(params, rows, structure);
    for (const bad of [
      {next: 1, slots: [{id: 7, members: ["a"]}, {id: 7, members: ["b"]}]},
      {next: 3, slots: [{id: 1, members: ["a"]}]},
      {next: 3, slots: [{id: 1, members: ["a", "b"]}, {id: 2, members: ["b"]}]},
      {next: 3, slots: [{id: 1, members: ["a"]}, {id: 2, members: ["stale"]}]},
      {next: 3, slots: [{id: 1, members: []}, {id: 2, members: ["a", "b"]}]},
    ]) rejects(() => validateStructure(params, rows, bad));
  });

  test("validated trial rejects nonpositive gain threshold, unbounded weights, duplicate or test probes", () => {
    const f = fixture();
    rejects(() => new NeuralRevisionTrial({...f.options, config: {...f.options.config, minGain: 0}}));
    rejects(() => new NeuralRevisionTrial({...f.options, config: {...f.options.config, lambda: Number.MAX_VALUE}}));
    rejects(() => new NeuralRevisionTrial({...f.options, config: {...f.options.config, retain: 1.1}}));
    rejects(() => new NeuralRevisionTrial({...f.options, probes: [{...f.options.probes[0], w: Number.MAX_VALUE}, f.options.probes[1]]}));
    rejects(() => new NeuralRevisionTrial({...f.options, probes: [f.options.probes[0], f.options.probes[0]]}));
    rejects(() => new NeuralRevisionTrial({...f.options, probes: [{ref: f.Q("historical"), role: "target", w: 1}, f.options.probes[1]]}));
  });

  test("mandatory ledger correction survives rejected neural proposal; historical view and frozen decision remain unchanged", () => {
    const f = fixture(), trial = new NeuralRevisionTrial(f.options), initial = trial.initial;
    const historical = f.policy.view(f.Q("historical"));
    const oldPrediction = D.relationGraph(f.options.params, historical.query, historical.rows, initial.state, false);
    const identity = trial.bindingIdentity;
    f.options.probes[0].role = "protected"; f.options.config.retain = 1; f.options.params[0] += .01;
    check(trial.bindingIdentity === identity, "caller changed bound contract");
    f.correct(); const repaired = trial.repair();
    const stale = key(f.Q("a00r1")), current = key(f.Q("a00r2"));
    check(!repaired.rows.some(row => row.revision === stale) && repaired.rows.some(row => row.revision === current), "mandatory correction missing");
    const candidate = mergedStructure(params, repaired.rows, repaired.state); trial.propose(candidate); candidate.slots[0].members.length = 0;
    rejects(() => trial.propose(repaired.state));
    f.labels(); const decision = trial.evaluate();
    check(!decision.accepted && decision.protectedBound > 0 && same(decision.selectedStructure, validateStructure(params, repaired.rows, repaired.state)), "rejection fallback");
    check(same(f.policy.view(f.Q("historical")), historical), "historical view changed");
    const currentRef = f.probe("current", 7, 0, 0), currentView = f.policy.view(currentRef);
    check(same(currentView.rows, repaired.rows), "current common cohort");
    const fresh = D.relationGraph(params, currentView.query, currentView.rows, repaired.state, false);
    const correctionCertificate = S.memoryCertificate(params, historical.query, oldPrediction, fresh);
    check(correctionCertificate.observedTV > 0, "correction had no numerical influence");
    f.ledger.correct("s", "target-probe", "target-probe-label", "target-probe-label2", 8, {status: "OTHER_ERROR"}, "later scoring correction");
    check(same(trial.evaluate(), decision), "frozen decision rewritten");
    const completions = Array.from({length: 5}, (_, y) => L.decide(decision.scoreRows.map(row => row.y === null ? {...row, y} : row), "revise", decision.baselineStructure.slots.length, decision.candidateStructure.slots.length, {lambda: .001, retain: 0, minGain: .0001}).lower);
    check(Math.abs(decision.score.lower - Math.min(...completions)) < 1e-12 && Math.abs(decision.score.upper - Math.max(...completions)) < 1e-12, "actual neural missing-label bounds");
    const probeQueries = trial.proposal.predictions.map(probe => ({id: probe.id, role: probe.role, query: probe.query}));
    const closure = dependencyClosure(repaired.rows, repaired.rows, "dynamicB", probeQueries, {before: repaired.state, after: decision.candidateStructure});
    check(!closure.episodicRisk && closure.relationRisk && closure.queryRisk.every(q => q.dependencyRisk), "proposal risk scope");
    metrics.trial = {initialCutoff: initial.cutoff, repairedCutoff: repaired.cutoff, labelCutoff: decision.labelCutoff, baselineSlots: decision.baselineStructure.slots.length, candidateSlots: decision.candidateStructure.slots.length, accepted: decision.accepted, protectedBound: decision.protectedBound, score: decision.score, correctionCertificate, proposalClosure: closure, staleRevisionRemoved: true, historicalViewUnchanged: true, laterLabelCorrectionDoesNotRewriteDecision: true};
  });

  test("pre-proposal labels, incomplete labels and changed support are rejected by phase/cutoff contract", () => {
    const early = fixture(); early.labels(); rejects(() => new NeuralRevisionTrial(early.options));
    const late = fixture(), trial = new NeuralRevisionTrial(late.options); late.correct(); const repaired = trial.repair(); trial.propose(repaired.state);
    rejects(() => trial.evaluate());
    late.ledger.correct("s", "a11", "a11r1", "a11r2", 6, {status: "OK"}, "support changed after proposal");
    late.labels(undefined, 7); rejects(() => trial.evaluate());
    const leaked = fixture(), second = new NeuralRevisionTrial(leaked.options); leaked.correct(); second.repair(); leaked.labels(); rejects(() => second.propose(second.repaired.state));
  });

  test("revision-only common cohort rejects group changes and stale probe support", () => {
    const f = fixture(), trial = new NeuralRevisionTrial(f.options);
    f.ledger.correct("s", "a00", "a00r1", "a00r2", 5, {group: "new-group"}, "group change outside contract");
    rejects(() => trial.repair());
    // The fixed fixture has all its declared source captures initially observed.
    // A previously unobserved capture can be demonstrated with a withdrawn row:
    const g = fixture(); g.ledger.retract("s", "a00", "a00r1", 4, "withdraw before trial");
    // Existing probe historical supports no longer equal this complete cohort.
    rejects(() => new NeuralRevisionTrial(g.options));
  });

  test("all missing labels and zero-gain identity proposal are never accepted", () => {
    for (const missing of [true, false]) {
      const f = fixture(), trial = new NeuralRevisionTrial({...f.options, config: {...f.options.config, retain: .01}});
      f.correct(); const repaired = trial.repair(); trial.propose(repaired.state);
      f.labels(missing ? [null, null, null] : ["OK", "OTHER_ERROR", "OK"]);
      const result = trial.evaluate(); check(!result.accepted, "identity or missing accepted");
      if (missing) check(result.score.known === 0, "missing counted as known");
      else check(result.score.lower === 0 && result.score.gain === 0, "identity gain");
    }
  });

  test("a fixed loose compression tolerance can admit a real neural merge with derived slot counts", () => {
    const f = fixture(), trial = new NeuralRevisionTrial({...f.options, mode: "compress", config: {lambda: .01, retain: .01, minGain: .0001}});
    f.correct(); const repaired = trial.repair();
    const candidate = mergedStructure(params, repaired.rows, repaired.state);
    trial.propose(candidate); f.labels(["OK", "OTHER_ERROR", "OK"]);
    const decision = trial.evaluate();
    check(repaired.state.slots.length > candidate.slots.length && decision.accepted && decision.protectedBound > 0 && same(decision.selectedStructure, candidate), "constructed compression acceptance");
    metrics.compression = {baselineSlots: repaired.state.slots.length, candidateSlots: candidate.slots.length, score: decision.score, protectedBound: decision.protectedBound, accepted: decision.accepted, interpretation: "Illustrative predetermined tolerance/penalty; no efficacy or calibration claim."};
  });

  test("first-complete label cutoff cannot replace an earlier scoring outcome", () => {
    const f = fixture(), trial = new NeuralRevisionTrial(f.options);
    f.correct(); const repaired = trial.repair(); trial.propose(repaired.state);
    f.observe("target-probe", "target-first", 6, "OK");
    f.ledger.correct("s", "target-probe", "target-first", "target-second", 6, {status: "OTHER_ERROR"}, "label changed before completion");
    f.observe("protected-probe", "protected-first", 6, "OTHER_ERROR");
    f.observe("missing-probe", "missing-first", 6, null);
    rejects(() => trial.evaluate());
  });

  test("no protected obligation cannot make a revision admissible", () => {
    const f = fixture(), trial = new NeuralRevisionTrial({...f.options, probes: f.options.probes.filter(probe => probe.role === "target")});
    f.correct(); const repaired = trial.repair(); trial.propose(mergedStructure(params, repaired.rows, repaired.state));
    f.labels(["OK", "OTHER_ERROR", "OK"]);
    const decision = trial.evaluate(); check(!decision.accepted && decision.protectedBound === null && decision.score.protectedCount === 0, "empty protection");
  });

  return {passed: tests.filter(test => test.status === "PASS").length, failed: tests.filter(test => test.status === "FAIL").length, tests, metrics,
    scope: "M3 fixed constructed dependency, sensitivity and revision-trial witnesses. Same-input corrected-cohort diagnostics; no learning, held-out efficacy, semantic locality, global preregistration or M3 freeze."};
}

export {dependencyClosure, fixture, run};
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const result = run(); console.log(JSON.stringify(result, null, 2)); if (result.failed) process.exitCode = 1;
}
