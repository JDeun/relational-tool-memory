import assert from "node:assert/strict";
import {sign, verify} from "node:crypto";
import {canonical} from "../reference/evidence-contract-v0.2.mjs";
import {scopePayloadHash} from "./scope-receipt.mjs";

const schema = "rtm/read-receipt/1";
const capturedSchema = "rtm/captured-read-receipt/1";
const id = value => typeof value === "string" && value.length > 0;
const encode = body => Buffer.from(canonical(body));

function binding({batch, id: job, role, contract, bytes, flags}) {
  assert(id(batch) && id(job) && id(contract) && Buffer.isBuffer(bytes) &&
    ["support", "probe"].includes(role) && Number.isSafeInteger(flags) && flags >= 0);
  return {schema, batch, id: job, role, contract, sha256: scopePayloadHash(bytes), flags};
}

function issue(expected, {worker, revision}, failed, signingKey) {
  assert(id(worker) && id(revision) && typeof failed === "boolean");
  const body = {...expected, worker, revision, failed};
  return {body, signature: sign(null, encode(body), signingKey).toString("hex")};
}

function verifyBound(expected, envelope, trustKey) {
  const {body, signature} = envelope ?? {};
  if (!body || Object.keys(body).length !== Object.keys(expected).length + 3 ||
    !Object.entries(expected).every(([key, value]) => body[key] === value) ||
    !id(body.worker) || !id(body.revision) || typeof body.failed !== "boolean" ||
    typeof signature !== "string" || !/^[0-9a-f]{128}$/.test(signature)) return null;
  return verify(null, encode(body), trustKey, Buffer.from(signature, "hex")) ? body : null;
}

export function issueReadReceipt(request, state, failed, signingKey) {
  return issue(binding(request), state, failed, signingKey);
}

export function boundRead(request, envelope, trustKey) {
  return verifyBound(binding(request), envelope, trustKey);
}

export function issueCapturedReadReceipt(request, state, failed, signingKey) {
  assert(id(state.capture));
  return issue({...binding(request), schema: capturedSchema, capture: state.capture}, state, failed, signingKey);
}

export function verifiedPairXor(group, envelopes, trustKey) {
  return verifiedPairEvidence(group, envelopes, trustKey)?.vote ?? null;
}

export function verifiedPairEvidence(group, envelopes, trustKey) {
  if (!id(group.capture) || !id(group.worker) || !id(group.revision) ||
    group.supports.length !== 1 || envelopes?.length !== 2) return null;
  const [support] = group.supports;
  const probe = group.probe;
  if (support.role !== "support" || probe.role !== "probe" || support.id === probe.id ||
    support.batch !== probe.batch || support.contract !== probe.contract ||
    ![0, 1].includes(support.normalization)) return null;
  const verified = [support, probe].map((job, i) =>
    verifyBound({...binding(job), schema: capturedSchema, capture: group.capture}, envelopes[i], trustKey));
  if (!verified.every(row => row?.worker === group.worker && row?.revision === group.revision)) return null;
  const probeBit = Number(verified[1].failed);
  return {vote: Number(verified[0].failed) ^ support.normalization ^ probeBit, probeBit};
}

export function boundProbeGroup(group, envelopes, trustKey) {
  const jobs = [...group.supports, group.probe];
  if (!id(group.worker) || !id(group.revision) || !group.supports.length || group.probe.role !== "probe" ||
    !group.supports.every(job => job.role === "support") ||
    jobs.length !== envelopes?.length || new Set(jobs.map(job => job.id)).size !== jobs.length) return null;
  const verified = jobs.map((job, i) => boundRead(job, envelopes[i], trustKey));
  return verified.every(row => row?.worker === group.worker && row?.revision === group.revision) ? verified : null;
}
