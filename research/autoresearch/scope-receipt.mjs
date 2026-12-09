import assert from "node:assert/strict";
import {createHash, sign, verify} from "node:crypto";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";

const schema = "rtm/scope-receipt/1";
export const scopePayloadHash = bytes => createHash("sha256").update(bytes).digest("hex");
const signedBytes = body => Buffer.from(canonical(body));

export function issueScopeReceipt(input, scope, signingKey) {
  assert(typeof input.id === "string" && input.id.length > 0 && Buffer.isBuffer(input.bytes)
    && typeof input.contract === "string" && input.contract.length > 0 && typeof scope === "boolean");
  const body = {schema, id: input.id, contract: input.contract, sha256: scopePayloadHash(input.bytes), scope};
  return {body, signature: sign(null, signedBytes(body), signingKey).toString("hex")};
}

export function authenticScopeReceipt(receipt, trustKey) {
  const {body, signature} = receipt ?? {};
  if (!body || Object.keys(body).length !== 5 || body.schema !== schema
    || typeof body.id !== "string" || typeof body.contract !== "string" || typeof body.scope !== "boolean"
    || typeof body.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(body.sha256)
    || typeof signature !== "string" || !/^[0-9a-f]{128}$/.test(signature)) return null;
  return verify(null, signedBytes(body), trustKey, Buffer.from(signature, "hex")) ? body : null;
}

export function boundScopeValue(input, receipt, trustKey) {
  if (!Buffer.isBuffer(input.bytes)) return null;
  const body = authenticScopeReceipt(receipt, trustKey);
  if (!body || body.id !== input.id || body.contract !== input.contract || body.sha256 !== scopePayloadHash(input.bytes)) {
    return null;
  }
  return body.scope;
}
