import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {connector} from "./math-parallel-pilot-v0.5.mjs";

const backbone = Object.freeze({
  id: "Qwen/Qwen3-0.6B-Base", revision: "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
  layers: 28, afterLayer: 13, hidden: 1024, memory: 64, tokens: 151936,
  contextCap: 2048, outputCap: 256,
});

function delta(hidden, readMemory, parameters, enabled) {
  assert(hidden.length === backbone.hidden, "backbone shape");
  if (enabled) {
    assert(parameters.W.length === backbone.hidden && parameters.W.every(row => row.length === backbone.memory),
      "bridge shape");
    const squared = parameters.W.reduce((total, row) => total + row.reduce((x, w) => x + w * w, 0), 0);
    // Bound is checked again at checkpoint load. Reference margin avoids accepting roundoff outside the box.
    assert(squared <= 1 / 64 - 1e-12, "bridge residual budget");
  }
  return connector(hidden, readMemory, parameters, enabled);
}

function identity({tokenizer, prefix, mask, decision, epoch, weights, dtype, execution}) {
  assert([tokenizer, epoch, weights].every(x => typeof x === "string" && /^[0-9a-f]{64}$/.test(x)),
    "artifact binding");
  assert(Array.isArray(prefix) && prefix.length > 0 && prefix.length <= backbone.contextCap
    && prefix.every(x => Number.isInteger(x) && x >= 0 && x < backbone.tokens)
    && Array.isArray(mask) && mask.length === prefix.length && mask.every(x => x === 1), "unpadded token prefix");
  assert(decision === prefix.length - 1 && ["binary64-reference", "bf16-backbone-fp32-bridge"].includes(dtype)
    && ["on", "off"].includes(execution), "injection position or precision");
  return createHash("sha256").update(canonical({backbone, tokenizer, prefix, mask, decision, epoch, weights, dtype, execution}))
    .digest("hex");
}

function run() {
  const tests = [];
  const test = (name, body) => { body(); tests.push(name); };
  test("frozen adapter bypass preserves the full hidden state without touching memory", () => {
    const h = Array(1024).fill(-0);
    assert.deepEqual(delta(h, () => assert.fail("disabled memory read"), null, false).h, h);
  });
  test("active projection has the full design dimensions and bounded residual", () => {
    const h = Array(1024).fill(.1), x = Array(64).fill(1);
    const params = {W: Array.from({length: 1024}, () => Array(64).fill(1 / 4096)),
      g: Array(1088).fill(0), b: 0};
    assert.equal(1024 * 64 + 1088 + 1, 66625);
    const out = delta(h, () => x, params, true);
    const norm = Math.hypot(...out.residual);
    assert(norm > 0 && norm < 1);
    const over = {...params, W: params.W.map(row => row.map(w => w * 8))};
    assert.throws(() => delta(h, () => x, over, true), /residual budget/);
  });
  test("cache identity changes with data, precision, or execution mode", () => {
    const data = {tokenizer: "a".repeat(64), prefix: [1, 2, 3], mask: [1, 1, 1], decision: 2,
      epoch: "b".repeat(64), weights: "c".repeat(64), dtype: "binary64-reference", execution: "on"};
    const key = identity(data);
    assert.equal(key, identity({...data}));
    for (const change of [{epoch: "d".repeat(64)}, {prefix: [1, 2, 4]},
      {dtype: "bf16-backbone-fp32-bridge"}, {execution: "off"}]) {
      assert.notEqual(key, identity({...data, ...change}));
    }
    assert.throws(() => identity({...data, decision: 1}), /position/);
  });
  return {passed: tests.length, tests, backbone};
}

export {backbone, delta, identity};
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(run(), null, 2));
}
