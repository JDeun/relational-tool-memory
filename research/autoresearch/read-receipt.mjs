import assert from "node:assert/strict";
import {sign, verify} from "node:crypto";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {scopePayloadHash} from "./scope-receipt.mjs";

const schema = "rtm/read-receipt/1";
const id = value => typeof value === "string" && value.length > 0;
const encode = body => Buffer.from(canonical(body));

function binding({batch, id: job, role, contract, bytes, flags}) {
  assert(id(batch) && id(job) && id(contract) && Buffer.isBuffer(bytes) &&
    ["support", "probe"].includes(role) && Number.isSafeInteger(flags) && flags >= 0);
  return {schema, batch, id: job, role, contract, sha256: scopePayloadHash(bytes), flags};
}

export function issueReadReceipt(request, {worker, revision}, failed, signingKey) {
  assert(id(worker) && id(revision) && typeof failed === "boolean");
  const body = {...binding(request), worker, revision, failed};
  return {body, signature: sign(null, encode(body), signingKey).toString("hex")};
}

export function boundRead(request, envelope, trustKey) {
  const expected = binding(request);
  const {body, signature} = envelope ?? {};
  if (!body || Object.keys(body).length !== 10 ||
    !Object.entries(expected).every(([key, value]) => body[key] === value) ||
    !id(body.worker) || !id(body.revision) || typeof body.failed !== "boolean" ||
    typeof signature !== "string" || !/^[0-9a-f]{128}$/.test(signature)) return null;
  return verify(null, encode(body), trustKey, Buffer.from(signature, "hex")) ? body : null;
}

export function boundProbeGroup(group, envelopes, trustKey) {
  const jobs = [...group.supports, group.probe];
  if (!id(group.worker) || !id(group.revision) || !group.supports.length || group.probe.role !== "probe" ||
    !group.supports.every(job => job.role === "support") ||
    jobs.length !== envelopes?.length || new Set(jobs.map(job => job.id)).size !== jobs.length) return null;
  const verified = jobs.map((job, i) => boundRead(job, envelopes[i], trustKey));
  return verified.every(row => row?.worker === group.worker && row?.revision === group.revision) ? verified : null;
}
