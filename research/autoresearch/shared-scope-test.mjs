import assert from "node:assert/strict";
import {generateKeyPairSync} from "node:crypto";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {csvFixtures} from "./csv-relation.mjs";
import {authenticScopeReceipt, boundScopeValue, issueScopeReceipt, scopePayloadHash} from "./scope-receipt.mjs";
import {decodeFailure} from "./word-codec-fixtures.mjs";
import {currentScope, issueScope, wordScopeContract} from "./word-scope-proof.mjs";

const {examples, readerCalls, python} = csvFixtures(["shared-payloads"]);
const issuer = generateKeyPairSync("ed25519");
const accepted = {own: 0, crossPayloadOnly: 0, crossBound: 0, alteredContract: 0};

const records = examples.map(item => {
  const bytes = Buffer.from(item.input);
  assert.equal(bytes.length, 4);
  const reader = item.reader ? ";" : ",";
  const csv = {id: item.id, bytes, contract: canonical({tool: "csv/v1", writer: ",", reader, quoting: "minimal"})};
  const word = {id: item.id, bytes, contract: wordScopeContract};
  const result = decodeFailure(bytes, item.reader ? bytes.readUInt32BE() : bytes.readUInt32LE(), 3);
  const csvProof = issueScopeReceipt(csv, reader === ",", issuer.privateKey);
  const wordProof = issueScope(word, issuer.privateKey);
  assert.equal(csvProof.body.sha256, wordProof.body.sha256);
  assert.equal(boundScopeValue(csv, csvProof, issuer.publicKey), reader === ",");
  assert.equal(currentScope(word, wordProof, issuer.publicKey), false);
  accepted.own += 2;
  for (const [input, proof] of [[csv, wordProof], [word, csvProof]]) {
    const body = authenticScopeReceipt(proof, issuer.publicKey);
    accepted.crossPayloadOnly += Number(body?.id === input.id && body.sha256 === scopePayloadHash(input.bytes));
    accepted.crossBound += Number(boundScopeValue(input, proof, issuer.publicKey) !== null);
    const altered = {...proof, body: {...proof.body, contract: input.contract}};
    accepted.alteredContract += Number(boundScopeValue(input, altered, issuer.publicKey) !== null);
  }
  return {id: item.id, csvOutcome: item.outcome, wordOutcome: result, csvScope: csvProof.body.scope, wordScope: wordProof.body.scope};
});

assert.deepEqual(accepted, {own: 64, crossPayloadOnly: 64, crossBound: 0, alteredContract: 0});
assert.equal(records.filter(row => row.csvScope !== row.wordScope).length, 16);
assert.equal(readerCalls, records.length);
console.log(JSON.stringify({run: "056", python, sharedPayloads: records.length, csvReaderCalls: readerCalls,
  wordDecoderCalls: records.length, accepted, records}, null, 2));
