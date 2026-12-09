import assert from "node:assert/strict";
import {reversalInvariant} from "./word-codec-fixtures.mjs";
import {authenticScopeReceipt, boundScopeValue, issueScopeReceipt} from "./scope-receipt.mjs";

export const wordScopeContract = "uint32/reversal/v1";
export function issueScope(input, signingKey) {
  assert.equal(input.contract, wordScopeContract, "supported scope contract");
  return issueScopeReceipt(input, reversalInvariant(input.bytes), signingKey);
}

export function authenticScope(input, receipt, trustKey) {
  if (!Buffer.isBuffer(input.bytes) || input.bytes.length !== 4) return null;
  const body = authenticScopeReceipt(receipt, trustKey);
  return body?.id === input.id ? body.scope : null;
}

export function currentScope(input, receipt, trustKey) {
  if (input.contract !== wordScopeContract || !Buffer.isBuffer(input.bytes) || input.bytes.length !== 4) return null;
  return boundScopeValue(input, receipt, trustKey);
}
