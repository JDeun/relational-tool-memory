import assert from "node:assert/strict";
import {createHash, sign, verify} from "node:crypto";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {reversalInvariant} from "./word-codec-fixtures.mjs";

export const wordScopeContract = "uint32/reversal/v1";
const hash = bytes => createHash("sha256").update(bytes).digest("hex");
const signedBytes = body => Buffer.from(canonical(body));

export function issueScope(input, signingKey) {
  assert.equal(input.contract, wordScopeContract, "supported scope contract");
  const body = {id: input.id, contract: input.contract, sha256: hash(input.bytes), invariant: reversalInvariant(input.bytes)};
  return {body, signature: sign(null, signedBytes(body), signingKey)};
}

export function authenticScope(input, receipt, trustKey) {
  if (!Buffer.isBuffer(input.bytes) || input.bytes.length !== 4
    || !receipt?.body || !Buffer.isBuffer(receipt.signature)) return null;
  const {body, signature} = receipt;
  if (typeof body.invariant !== "boolean" || body.id !== input.id || !verify(null, signedBytes(body), trustKey, signature)) {
    return null;
  }
  return body.invariant;
}

export function currentScope(input, receipt, trustKey) {
  if (input.contract !== wordScopeContract) return null;
  const invariant = authenticScope(input, receipt, trustKey);
  if (invariant === null || receipt.body.contract !== input.contract || receipt.body.sha256 !== hash(input.bytes)) return null;
  return invariant;
}
