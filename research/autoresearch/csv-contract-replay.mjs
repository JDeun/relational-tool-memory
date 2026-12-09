import assert from "node:assert/strict";
import {generateKeyPairSync} from "node:crypto";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {csvFixtures, scopedCsv} from "./csv-relation.mjs";
import {digest} from "./word-codec-fixtures.mjs";
import {authenticScopeReceipt, boundScopeValue, issueScopeReceipt, scopePayloadHash} from "./scope-receipt.mjs";

const {training, pairs, writerCalls, readerCalls, python} = csvFixtures(["contract-pairs"]);
const {regular, quoteRisk} = scopedCsv(training);
const {privateKey, publicKey} = generateKeyPairSync("ed25519");
const brier = (p, y) => 2 * (p - y) ** 2;

function context(contractEscape) {
  return {writer: "csv/quote-none/backslash", reader: contractEscape ? "csv/quote-none/backslash" : "csv/quote-none/no-escape"};
}

function scopeInput(item, current) {
  return {id: item.id, bytes: Buffer.from(item.input), contract: canonical({tool: "csv/v1", ...current})};
}

function certify(item, current) {
  return issueScopeReceipt(scopeInput(item, current), current.writer === current.reader, privateKey);
}

function admit(item, current, proof, bound) {
  const input = scopeInput(item, current);
  if (bound) return boundScopeValue(input, proof, publicKey);
  const body = authenticScopeReceipt(proof, publicKey);
  return body?.id === input.id && body.sha256 === scopePayloadHash(input.bytes) ? body.scope : null;
}

function predict(compatible, p) {
  if (compatible === null) return {p: (p + quoteRisk) / 2, action: "HOLD"};
  const risk = compatible ? p : quoteRisk;
  return {p: risk, action: risk <= 0.1 ? "PROCEED" : risk >= 0.9 ? "SKIP" : "HOLD"};
}

const records = pairs.map(item => {
  const old = context(item.oldEscape), current = context(item.newEscape);
  const previousProof = certify(item, old), currentProof = certify(item, current);
  assert.notEqual(old.reader, current.reader);
  assert.equal(previousProof.body.sha256, currentProof.body.sha256);
  assert.equal(admit(item, old, previousProof, true), item.oldEscape);
  assert.equal(admit(item, current, currentProof, true), item.newEscape);
  const p = regular.predict(item.query, item.rows);
  return {id: item.id, oldReader: old.reader, newReader: current.reader, oldOutcome: item.oldOutcome, outcome: item.outcome,
    payloadOnly: predict(admit(item, current, previousProof, false), p),
    boundStale: predict(admit(item, current, previousProof, true), p),
    boundFresh: predict(admit(item, current, currentProof, true), p)};
});

const score = name => ({
  brier: records.reduce((sum, row) => sum + brier(row[name].p, row.outcome), 0) / records.length,
  hold: records.filter(row => row[name].action === "HOLD").length,
  wrongAction: records.filter(row => row[name].action !== "HOLD"
    && Number(row[name].action === "SKIP") !== row.outcome).length,
});
const results = Object.fromEntries(["payloadOnly", "boundStale", "boundFresh"].map(name => [name, score(name)]));
const changedOutcomes = records.filter(row => row.oldOutcome !== row.outcome).length;
assert.equal(changedOutcomes, 16);
const keep = results.boundStale.hold === records.length && results.boundStale.wrongAction === 0
  && results.boundFresh.wrongAction === 0 && results.boundFresh.brier <= 0.02;
assert(keep);
console.log(JSON.stringify({run: "055", python, trainingDigest: digest(training).toString("hex"),
  selectedMask: regular.selected, writerCalls, readerCalls, scopeReceipts: 2 * records.length,
  unchangedPayloads: records.length, changedOutcomes, results, keep, records}, null, 2));
