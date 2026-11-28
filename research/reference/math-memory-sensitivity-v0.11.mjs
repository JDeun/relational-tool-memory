// M3: fixed-query, fixed-parameter memory-to-head inequalities.
// These are real-arithmetic bounds evaluated in binary64, not outward-rounded
// interval certificates and not a guarantee over queries absent from the audit.
import {pathToFileURL} from "node:url";
import * as M from "./math-backward-v0.2.mjs";
import * as W from "./math-parallel-pilot-v0.7.mjs";
import * as D from "./math-parallel-pilot-v0.8.mjs";

const C = M.C;
const CHECK_TOLERANCE = 2e-12;
const MEMORY = 2 * C.M;

function check(condition, message) {
  if (!condition) throw Error(message);
}

function vector(value, length, name) {
  check(Array.isArray(value) && value.length === length && value.every(Number.isFinite), name);
  return value.slice();
}

function dot(a, b) {
  let value = 0;
  for (let i = 0; i < a.length; i++) value += a[i] * b[i];
  return value;
}

function affine(matrix, input, outputSize, bias = true) {
  const width = input.length;
  return Array.from({length: outputSize}, (_, j) => {
    let value = bias ? matrix[outputSize * width + j] : 0;
    for (let i = 0; i < width; i++) value += matrix[j * width + i] * input[i];
    return value;
  });
}

function maxDifference(a, b) {
  return Math.max(0, ...a.map((value, i) => Math.abs(value - b[i])));
}

function tv(a, b) {
  return a.reduce((value, p, i) => value + Math.abs(p - b[i]), 0) / 2;
}

function fixedHead(params, query) {
  M.validateParams(params);
  check(query && query.y === null, "sensitivity is inference-only");
  const p = Array.from(params), weights = {};
  let offset = 0;
  for (const [name, length] of M.shapes) {
    weights[name] = p.slice(offset, offset + length);
    offset += length;
  }
  const p0 = vector(query.p0 ?? Array(C.Y).fill(1 / C.Y), C.Y, "prior shape");
  check(p0.every(value => value >= .01) && Math.abs(p0.reduce((a, b) => a + b, 0) - 1) < 1e-12, "prior domain");
  const tape = new M.VectorTape();
  const features = M.feature(tape, {emb: tape.c(weights.emb)}, query.x);
  const h = Array.from(tape.tanh(tape.affine(tape.c(weights.Wh), features.x, C.H)).v);
  return {weights, h, p0, ready: features.mask.every(Boolean)};
}

function applyHead(head, memory) {
  const m = vector(memory, MEMORY, "memory shape");
  check(m.every(value => Math.abs(value) <= 1 + 1e-12), "bounded memory domain");
  check(head.ready || m.every(value => value === 0), "unready query must have zero memory");
  const {weights, h, p0} = head;
  const activation = affine(weights.gate, [...h, ...m], 1)[0];
  // W.finish disables the gate only when the resulting memory is zero. Its
  // prediction therefore equals this continuous sigmoid extension at m = 0.
  const gate = M.stableSigmoid(activation);
  const projected = affine(weights.Wo, m, C.H, false);
  const hp = h.map((value, i) => value + gate * projected[i]);
  const logits = affine(weights.Wy, hp, C.Y).map((value, i) => value + Math.log(p0[i]));
  const maximum = Math.max(...logits);
  const exponentials = logits.map(value => Math.exp(value - maximum));
  const denominator = exponentials.reduce((a, b) => a + b, 0);
  const probabilities = exponentials.map((value, i) => (1 - C.kappa) * value / denominator + C.kappa * p0[i]);
  return {m, h: h.slice(), hp, p: probabilities, gate, activation, projected, logits};
}

/** Evaluate the shared prediction head on a bounded memory vector. */
function memoryHead(params, query, memory) {
  return applyHead(fixedHead(params, query), memory);
}

/**
 * Conditional endpoint inequality for two actual forwards at one fixed query.
 *
 * The caller must execute both forwards with the same complete parameter and
 * query snapshot. Reconstruction below verifies h and the shared head; it does
 * not authenticate the provenance of supplied mE/mR or the support/structure.
 *
 * Write z_i = Wo m_i and g_i = sigmoid(a + v.m_i). Then
 *   |g_1-g_0| <= min(1, |v.(m_1-m_0)|/4).
 * For any pair of output rows u_j,u_k of Wy, put c = u_j-u_k.
 * The logit-difference range is bounded by the maximum pairwise value
 *   min(g_1 |c.(z_1-z_0)| + dg |c.z_0|,
 *       g_0 |c.(z_1-z_0)| + dg |c.z_1|).
 * Softmax integration gives TV <= range(delta logits)/4. Its derivative
 * satisfies 1/2 E|d-E d| <= (max d-min d)/4 for each point of the segment.
 * The common prior mixture multiplies this TV by 1-kappa.
 */
function memoryCertificate(params, query, before, after) {
  const head = fixedHead(params, query);
  const endpoints = [before, after].map((endpoint, index) => {
    check(endpoint && typeof endpoint === "object", "endpoint");
    const m = [...vector(endpoint.mE, C.M, "mE"), ...vector(endpoint.mR, C.M, "mR")];
    const reconstructed = applyHead(head, m);
    const errors = [
      maxDifference(vector(endpoint.h, C.H, "endpoint h"), reconstructed.h),
      maxDifference(vector(endpoint.hp, C.H, "endpoint hp"), reconstructed.hp),
      maxDifference(vector(endpoint.p, C.Y, "endpoint p"), reconstructed.p),
    ];
    check(errors.every(value => value <= CHECK_TOLERANCE), `head mismatch at endpoint ${index}`);
    check(endpoint.p.every(value => value >= 1e-4 - 1e-15) && Math.abs(endpoint.p.reduce((a, b) => a + b, 0) - 1) < 1e-12, "endpoint probability");
    return {...reconstructed, reconstructionError: Math.max(...errors)};
  });
  const [old, next] = endpoints;
  const delta = next.m.map((value, i) => value - old.m[i]);
  const gateWeights = head.weights.gate.slice(C.H, C.H + MEMORY);
  const gateChangeBound = Math.min(1, Math.abs(dot(gateWeights, delta)) / 4);
  const projectedDelta = affine(head.weights.Wo, delta, C.H, false);
  let memoryLogitSpanBound = 0;
  for (let j = 0; j < C.Y; j++) {
    for (let k = j + 1; k < C.Y; k++) {
      const rowDifference = Array.from({length: C.H}, (_, i) => head.weights.Wy[j * C.H + i] - head.weights.Wy[k * C.H + i]);
      const change = Math.abs(dot(rowDifference, projectedDelta));
      const fromOld = next.gate * change + gateChangeBound * Math.abs(dot(rowDifference, old.projected));
      const fromNew = old.gate * change + gateChangeBound * Math.abs(dot(rowDifference, next.projected));
      memoryLogitSpanBound = Math.max(memoryLogitSpanBound, Math.min(fromOld, fromNew));
    }
  }
  const logitDifference = next.logits.map((value, i) => value - old.logits[i]);
  const logitSpan = Math.max(...logitDifference) - Math.min(...logitDifference);
  const endpointTVBound = (1 - C.kappa) * Math.min(1, logitSpan / 4);
  const memoryTVBound = (1 - C.kappa) * Math.min(1, memoryLogitSpanBound / 4);
  const observedTV = tv(before.p, after.p);
  // Diagnostics use tolerance; the uninflated mathematical bound is retained.
  check(Math.abs(next.gate - old.gate) <= gateChangeBound + CHECK_TOLERANCE, "gate inequality");
  check(logitSpan <= memoryLogitSpanBound + CHECK_TOLERANCE, "memory-to-logit inequality");
  check(observedTV <= endpointTVBound + CHECK_TOLERANCE, "softmax TV inequality");
  return {
    observedTV, endpointTVBound, memoryTVBound, gateChangeBound,
    canonicalGateBefore: old.gate, canonicalGateAfter: next.gate,
    memoryLInfinity: Math.max(...delta.map(Math.abs)),
    logitSpan, memoryLogitSpanBound,
    reconstructionMaxError: Math.max(old.reconstructionError, next.reconstructionError),
    checkTolerance: CHECK_TOLERANCE,
    arithmetic: "Real-arithmetic inequalities evaluated in binary64; no directed-rounding enclosure.",
  };
}

function run() {
  const tests = [], metrics = {};
  function test(name, body) {
    try { body(); tests.push({name, status: "PASS"}); }
    catch (error) { tests.push({name, status: "FAIL", error: String(error.stack ?? error)}); }
  }
  function rejects(body) {
    let rejected = false;
    try { body(); } catch { rejected = true; }
    check(rejected, "expected rejection");
  }
  const params = D.theta(), row = D.synthetic("one", 0), other = D.synthetic("two", 1, {y: 4});
  const query = {x: row.x, y: null, p0: Array(5).fill(.2)};
  const rows = [row, other], revised = [{...row, y: 4}, other];
  const structure = {next: 3, slots: [{id: 1, members: ["one"]}, {id: 2, members: ["two"]}]};
  const forwards = {
    A: (q, rs) => W.weightedForward(params, q, rs, "A", false),
    B: (q, rs) => W.weightedForward(params, q, rs, "B", false),
    dynamicB: (q, rs) => D.relationGraph(params, q, rs, rs.length ? structure : {next: 1, slots: []}, false),
  };
  test("actual A, static B, dynamic B head reconstruction and two TV bounds", () => {
    for (const [mode, forward] of Object.entries(forwards)) {
      const before = forward(query, rows), after = forward(query, revised);
      const result = memoryCertificate(params, query, before, after);
      check(result.observedTV > 0 && result.endpointTVBound <= result.memoryTVBound + CHECK_TOLERANCE, "nontrivial inequality");
      metrics[mode] = result;
    }
  });
  test("identity, empty support and zero-to-nonzero memory transitions", () => {
    for (const forward of Object.values(forwards)) {
      const empty = forward(query, []), nonempty = forward(query, rows);
      const identity = memoryCertificate(params, query, nonempty, nonempty);
      check(identity.observedTV === 0 && identity.endpointTVBound === 0 && identity.memoryTVBound === 0, "identity");
      memoryCertificate(params, query, empty, nonempty);
      memoryCertificate(params, query, nonempty, empty);
    }
  });
  test("unready query has exactly zero memory influence", () => {
    const q = {...query, x: query.x.map((x, i) => i ? x : 0)};
    for (const forward of Object.values(forwards)) {
      const result = memoryCertificate(params, q, forward(q, rows), forward(q, revised));
      check(result.observedTV === 0 && result.memoryTVBound === 0, "unknown query");
    }
    rejects(() => memoryHead(params, q, Array(MEMORY).fill(.1)));
  });
  test("mismatched query/head endpoints and invalid memory are rejected", () => {
    const a = forwards.A(query, rows), b = forwards.A(query, revised);
    rejects(() => memoryCertificate(params, {...query, y: 0}, a, b));
    rejects(() => memoryCertificate(params, query, {...a, h: a.h.map(x => x + .001)}, b));
    rejects(() => memoryCertificate(params, query, a, {...b, p: b.p.map((x, i) => x + (i === 0 ? .001 : i === 1 ? -.001 : 0))}));
    rejects(() => memoryHead(params, query, Array(MEMORY).fill(Infinity)));
    rejects(() => memoryHead(params, query, Array(MEMORY).fill(1.1)));
  });
  test("softmax range constant approaches equality for a two-class concentration", () => {
    const p = Array(M.N).fill(0);
    let offset = 0;
    for (const [name, length] of M.shapes) {
      if (name === "Wo") p[offset] = 1;
      if (name === "Wy") {
        p[offset] = 1; p[offset + C.H] = -1;
        for (let j = 2; j < C.Y; j++) p[offset + C.Y * C.H + j] = -5;
      }
      offset += length;
    }
    const q = {...query, p0: [.485, .485, .01, .01, .01]};
    const before = memoryHead(p, q, Array.from({length: MEMORY}, (_, i) => i === 0 ? -.001 : 0));
    const after = memoryHead(p, q, Array.from({length: MEMORY}, (_, i) => i === 0 ? .001 : 0));
    const toEndpoint = x => ({...x, mE: x.m.slice(0, C.M), mR: x.m.slice(C.M)});
    const result = memoryCertificate(p, q, toEndpoint(before), toEndpoint(after));
    const ratio = result.observedTV / result.endpointTVBound;
    check(ratio > .999 && ratio <= 1 + CHECK_TOLERANCE, "range constant");
    metrics.softmaxNearSharpRatio = ratio;
  });
  test("allowed parameter boundary caps a large logit change at the common-mixture mass", () => {
    const p = Array(M.N).fill(0);
    let offset = 0;
    for (const [name, length] of M.shapes) {
      if (name === "gate") p[offset + C.H + MEMORY] = 5;
      if (name === "Wo") p[offset] = 5;
      if (name === "Wy") { p[offset] = 5; p[offset + C.H] = -5; }
      offset += length;
    }
    const endpoint = sign => {
      const m = Array.from({length: MEMORY}, (_, i) => i === 0 ? sign : 0);
      return {...memoryHead(p, query, m), mE: m.slice(0, C.M), mR: m.slice(C.M)};
    };
    const result = memoryCertificate(p, query, endpoint(-1), endpoint(1));
    check(result.logitSpan > 90 && result.endpointTVBound === 1 - C.kappa && result.memoryTVBound === 1 - C.kappa, "mixture cap");
    check(result.observedTV > .98, "nontrivial stress fixture");
    metrics.parameterBoundary = result;
  });
  return {
    passed: tests.filter(test => test.status === "PASS").length,
    failed: tests.filter(test => test.status === "FAIL").length,
    tests, metrics,
    scope: "Fixed-query neural memory-to-head inequalities; binary64 fixtures, no population retention or semantic locality claim.",
  };
}

export {memoryHead, memoryCertificate, run};
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const result = run();
  console.log(JSON.stringify(result, null, 2));
  if (result.failed) process.exitCode = 1;
}
