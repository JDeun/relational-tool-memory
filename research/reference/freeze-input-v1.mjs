import assert from "node:assert/strict";
import {createHash, createPublicKey, generateKeyPairSync, sign, verify} from "node:crypto";
import {pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {fixture} from "./math-parallel-pilot-v0.11.mjs";

const digest = value => createHash("sha256").update(canonical(value)).digest("hex");
const operations = new Map([["observe", 3], ["correct", 5], ["retract", 3]]);
const caps = Object.freeze({
  support: 256, callsPerGroup: 32, timelineEvents: 2048, eventBytes: 65536, publications: 256,
  gradient: 128, forward: 5248, heldoutGroups: 16384, comparisons: 8,
});
const validId = x => typeof x === "string" && /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(x);
const validHash = x => typeof x === "string" && /^[0-9a-f]{64}$/.test(x);

function shape(value, names) {
  assert(value && typeof value === "object" && !Array.isArray(value)
    && Object.keys(value).length === names.length && names.every(key => Object.hasOwn(value, key)), "artifact schema");
}

function sourceVerifier(release, sources) {
  assert(validHash(release) && sources.length > 0, "release identity");
  const trust = new Map();
  for (const entry of sources) {
    shape(entry, ["id", "namespace", "publicKey", "operations"]);
    assert(validId(entry.id) && validId(entry.namespace) && !trust.has(entry.id), "source authority");
    const key = createPublicKey(entry.publicKey);
    assert.equal(key.asymmetricKeyType, "ed25519", "source key");
    assert(Array.isArray(entry.operations) && entry.operations.length > 0
      && entry.operations.every(command => operations.has(command))
      && new Set(entry.operations).size === entry.operations.length, "source operations");
    trust.set(entry.id, {namespace: entry.namespace, key, operations: [...entry.operations]});
  }
  const identity = digest([...trust].sort(([a], [b]) => a < b ? -1 : Number(a > b)).map(([id, entry]) => ({
    id, namespace: entry.namespace, operations: [...entry.operations].sort(),
    der: entry.key.export({format: "der", type: "spki"}).toString("hex"),
  })));
  return {identity, apply(ledger, wire, recordedAt) {
    shape(wire, ["body", "signature"]);
    const {body, signature} = wire;
    shape(body, ["release", "source", "namespace", "command", "args"]);
    const trusted = trust.get(body.source);
    assert(body.release === release && trusted && trusted.namespace === body.namespace
      && trusted.operations.includes(body.command), "source or release not authorized");
    assert(Array.isArray(body.args) && body.args.length === operations.get(body.command)
      && typeof signature === "string" && /^[0-9a-f]{128}$/.test(signature), "signed command");
    const bytes = canonical(body);
    assert(Buffer.byteLength(bytes, "utf8") <= caps.eventBytes, "signed event size");
    assert(verify(null, Buffer.from(bytes), trusted.key, Buffer.from(signature, "hex")), "source signature");
    assert(Number.isSafeInteger(recordedAt) && recordedAt >= 0 && ledger.size < caps.timelineEvents,
      "recorded time or timeline cap");
    const [capture, revision, ...tail] = JSON.parse(bytes).args;
    if (body.command === "correct") {
      const [replacement, fields, reason] = tail;
      return ledger.correct(body.namespace, capture, revision, replacement, recordedAt, fields, reason);
    }
    return ledger[body.command](body.namespace, capture, revision, recordedAt, ...tail);
  }};
}

function freezeInput({observations, groups, training, sourceRegistry, seeds}) {
  assert([observations, training, sourceRegistry].every(validHash), "artifact digest");
  assert(canonical(seeds) === "[11,23,47]", "frozen seeds");
  assert(Array.isArray(groups) && groups.length > 0, "group manifest");
  const seenIds = new Set(), resets = new Set(), familySplit = new Map();
  const splitCount = {train: 0, search: 0, final: 0};
  const groupPlan = groups.map(group => {
    shape(group, ["id", "family", "reset", "split", "calls"]);
    assert([group.id, group.family, group.reset].every(validId) && Object.hasOwn(splitCount, group.split)
      && !seenIds.has(group.id) && !resets.has(group.reset), "duplicate group or reset");
    assert(!familySplit.has(group.family) || familySplit.get(group.family) === group.split, "family crosses splits");
    assert(Number.isSafeInteger(group.calls) && group.calls >= 1 && group.calls <= caps.callsPerGroup, "call budget");
    seenIds.add(group.id);
    resets.add(group.reset);
    familySplit.set(group.family, group.split);
    splitCount[group.split]++;
    return {...group};
  }).sort((a, b) => a.id < b.id ? -1 : Number(a.id > b.id));
  assert(Object.values(splitCount).every(count => count > 0 && count <= caps.heldoutGroups), "split group count");
  return digest({schema: "rtm/frozen-input/1", observations, groups: groupPlan, training, sourceRegistry,
    seeds, caps, supportSchedule: [0, 1, 2, 4, 8, 16]});
}

function run() {
  const tests = [];
  function test(name, body) { body(); tests.push(name); }
  const {publicKey, privateKey} = generateKeyPairSync("ed25519");
  const release = digest("fixture");
  const auth = sourceVerifier(release, [{id: "collector", namespace: "s",
    publicKey: publicKey.export({type: "spki", format: "pem"}), operations: ["correct"]}]);
  const body = {release, source: "collector", namespace: "s", command: "correct",
    args: ["a00", "a00r1", "a00r2", {status: "OTHER_ERROR"}, "signed fixture"]};
  const signed = value => ({body: value, signature: sign(null, Buffer.from(canonical(value)), privateKey).toString("hex")});
  test("authenticated correction uses authoritative arrival order and preserves old view", () => {
    const f = fixture(), old = f.ledger.view(f.Q("historical"));
    const before = f.ledger.size, wire = signed(body);
    assert.equal(auth.apply(f.ledger, wire, 5), before + 1);
    assert.equal(auth.apply(f.ledger, wire, 5), before + 1);
    assert.equal(f.ledger.size, before + 1);
    assert.deepEqual(f.ledger.view(f.Q("historical")), old);
    assert(f.ledger.snapshot().active.some(row => row.revision === canonical(["s", "a00r2"])));
  });
  test("tampering, wrong key, namespace and release are rejected before append", () => {
    const {ledger} = fixture(), prefix = ledger.prefixIdentity();
    const wrong = generateKeyPairSync("ed25519").privateKey;
    const wire = signed(body);
    assert.throws(() => auth.apply(ledger, {...wire, body: {...body, args: [...body.args.slice(0, -1), "changed"]}}, 5), /signature/);
    assert.throws(() => auth.apply(ledger, {...wire, signature: sign(null, Buffer.from(canonical(body)), wrong).toString("hex")}, 5), /signature/);
    for (const change of [{namespace: "other"}, {source: "other"}, {release: digest("different")}, {command: "observe"}]) {
      assert.throws(() => auth.apply(ledger, signed({...body, ...change}), 5), /not authorized/);
    }
    assert.throws(() => auth.apply(ledger, wire, 0), /commit time/);
    assert.throws(() => auth.apply(ledger, signed({...body,
      args: [...body.args.slice(0, -1), "a".repeat(caps.eventBytes)]}), 5), /signed event size/);
    assert.equal(ledger.prefixIdentity(), prefix);
  });
  const plan = {observations: digest("raw"), training: digest("frozen views"), sourceRegistry: auth.identity,
    seeds: [11, 23, 47], groups: ["train", "search", "final"].map((split, index) => ({
      id: "g" + index, family: "family" + index, reset: "reset" + index, split, calls: 8,
    }))};
  test("data and budgets bind the same canonical plan for all arms", () => {
    const base = freezeInput(plan);
    assert.equal(base, freezeInput({...plan, groups: [...plan.groups].reverse()}));
    assert.notEqual(base, freezeInput({...plan, training: digest("different views")}));
    assert.notEqual(base, freezeInput({...plan, groups: plan.groups.map(x => ({...x, calls: 16}))}));
  });
  test("cross-split family, repeated reset, or overspent calls cannot freeze", () => {
    for (const [change, message] of [
      [{family: "family0"}, /family crosses/], [{reset: "reset0"}, /duplicate/],
      [{calls: caps.callsPerGroup + 1}, /call budget/], [{id: "g0"}, /duplicate/],
    ]) {
      assert.throws(() => freezeInput({...plan, groups: plan.groups.map((x, i) => i === 2 ? {...x, ...change} : x)}), message);
    }
  });
  return {passed: tests.length, tests};
}

export {caps, freezeInput, sourceVerifier};
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(run(), null, 2));
}
