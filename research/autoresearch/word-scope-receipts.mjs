import assert from "node:assert/strict";
import {createHash, generateKeyPairSync, sign, verify} from "node:crypto";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {fit} from "./model.mjs";
import {decodeFailure, digest, encodeWord, reversalInvariant, word16Episode, word32} from "./word-codec-fixtures.mjs";

const training = Array.from({length: 48}, (_, i) => word16Episode("train", i, i % 3));
const relation = fit(training, 64);
const {privateKey, publicKey} = generateKeyPairSync("ed25519");
const contract = "uint32/reversal/v1";
const hash = bytes => createHash("sha256").update(bytes).digest("hex");
const signedBytes = body => Buffer.from(canonical(body));
const brier = (probability, outcome) => 2 * (probability - outcome) ** 2;
let probes = 0;
let decoderCalls = 0;

function issue(input) {
  probes++;
  const body = {id: input.id, contract: input.contract, sha256: hash(input.bytes), invariant: reversalInvariant(input.bytes)};
  return {body, signature: sign(null, signedBytes(body), privateKey)};
}

function observe(input, receipt, bound) {
  if (!Buffer.isBuffer(input.bytes) || input.bytes.length !== 4
    || !receipt?.body || !Buffer.isBuffer(receipt.signature)) return null;
  const {body, signature} = receipt;
  if (typeof body.invariant !== "boolean" || body.id !== input.id || !verify(null, signedBytes(body), publicKey, signature)) {
    return null;
  }
  if (bound && (body.contract !== input.contract || body.sha256 !== hash(input.bytes))) return null;
  return body.invariant;
}

function prediction(scope, relationProbability) {
  if (scope === null) return {p: relationProbability / 2, admitted: false};
  return {p: scope ? 0 : relationProbability, admitted: true};
}

function fixture(index) {
  const id = `corrected-word-${index}`;
  const mode = index % 2;
  const oldSymmetric = (index >> 1 & 1) === 0;
  const make = (label, symmetric) => {
    const word = word32(`binding-050-${id}-${label}`, symmetric ? "symmetric" : "equal_edges");
    return {id, word, contract, bytes: encodeWord(word, 4, mode)};
  };
  const before = make("before", oldSymmetric);
  const revised = make("after", !oldSymmetric);
  const support = [0, 2].map(flags => {
    const word = word32(`binding-050-${id}-example-${flags}`, "different_edges");
    decoderCalls++;
    return {x: flags, y: decodeFailure(encodeWord(word, 4, mode), word, flags)};
  });
  const p = relation.predict(3, support);
  const oldProof = issue(before), revisedProof = issue(revised);
  assert.equal(observe(before, oldProof, true), oldSymmetric);
  const oldScope = observe(revised, oldProof, true);
  const newScope = observe(revised, revisedProof, true);
  assert.notEqual(newScope, null);
  const legacy = prediction(observe(revised, oldProof, false), p);
  const stale = prediction(oldScope, p);
  const fresh = prediction(newScope, p);
  const invalid = {
    tampered: observe(revised, {...revisedProof, body: {...revisedProof.body, invariant: !newScope}}, true),
    wrongContract: observe({...revised, contract: "uint32/reversal/v2"}, revisedProof, true),
    wrongCapture: observe({...revised, id: "another-capture"}, revisedProof, true),
  };
  assert(Object.values(invalid).every(value => value === null));
  assert.equal(observe({...revised, bytes: Buffer.alloc(0)}, revisedProof, true), null);
  decoderCalls++;
  const outcome = decodeFailure(revised.bytes, revised.word, 3);
  return {id, oldSymmetric, newSymmetric: newScope, outcome, legacy, stale, fresh};
}

const records = Array.from({length: 32}, (_, i) => fixture(i));
const results = Object.fromEntries(["legacy", "stale", "fresh"].map(name => [name, {
  brier: records.reduce((total, row) => total + brier(row[name].p, row.outcome), 0) / records.length,
  admitted: records.filter(row => row[name].admitted).length,
  falseCertainty: records.filter(row => row[name].admitted && row[name].p === 0 && row.outcome === 1).length,
}]));
assert.equal(probes, records.length * 2);
assert.equal(decoderCalls, records.length * 3);
const passed = results.stale.admitted === 0 && results.stale.falseCertainty === 0
  && results.fresh.admitted === records.length && results.fresh.brier <= 0.01;
assert(passed);
console.log(JSON.stringify({run: "050", trainingDigest: digest(training).toString("hex"), contract,
  probes, evaluationDecoderCalls: decoderCalls, invalidReceiptChecks: records.length * 3,
  results, passed, records}, null, 2));
