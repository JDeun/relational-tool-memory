import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {STATUS} from "./outcome-transfer-v0.1.mjs";
import {caps} from "./freeze-input-v1.mjs";

const families = Object.freeze({
  train: Object.freeze([0, 1, 2, 4, 7, 8, 11, 15]),
  search: Object.freeze([3, 5, 10, 12]),
  final: Object.freeze([6, 9, 13, 14]),
});
const size = Object.freeze({train: 4096, search: 4096, final: 16384});
const calls = 16;
const fields = [
  ["operation", "convert", "translate"], ["inputUnit", "m", "kg"], ["outputUnit", "cm", "g"],
  ["protocol", "rpc", "http"], ["schemaClass", "scalar", "vector"],
  ["auth", "valid", "invalid"], ["network", "online", "offline"],
  ["inputBand", "small", "large"], ["actionShape", "one", "two"],
];
const bit = (value, index) => value >> index & 1;
const hash = input => createHash("sha256").update(canonical(input)).digest();
const outcomeThresholds = Object.freeze([61440, 61440, 49152, 12288]);
const missingThreshold = truth => truth === "OK" ? 4096 : 16384;

export function captureCategories(captured) {
  return fields.map(([name, zero, one]) => {
    assert(captured[name] === zero || captured[name] === one, "out-of-contract captured field");
    return captured[name] === zero ? 2 : 3;
  });
}

function outcome(x, [network, auth, input, other]) {
  if (x[6] && network < outcomeThresholds[0]) return "TRANSPORT_ERROR";
  if (x[5] && auth < outcomeThresholds[1]) return "AUTH_REJECTED";
  if ((x[1] !== x[2] || x[4] && x[7] && !x[8]) && input < outcomeThresholds[2]) return "INPUT_REJECTED";
  if ((x[0] ^ x[3] ^ x[8]) && other < outcomeThresholds[3]) return "OTHER_ERROR";
  return "OK";
}

function outcomeMasses(bits) {
  const labels = Object.keys(STATUS), masses = Array(labels.length).fill(0);
  for (let mask = 0; mask < 16; mask++) {
    const chance = outcomeThresholds.reduce((p, bound, i) => p * ((mask >> i & 1) ? bound : 65536 - bound) / 65536, 1);
    const draws = outcomeThresholds.map((bound, i) => (mask >> i & 1) ? 0 : bound);
    masses[labels.indexOf(outcome(bits, draws))] += chance;
  }
  assert.equal(masses.reduce((a, b) => a + b, 0), 1);
  return masses;
}

function scenarioBits(family, split, call, context) {
  const x = [bit(family, 3), bit(family, 2), bit(family, 1), bit(family, 0), ...context];
  if (split === "train" && x[7] && x[8] && !x[4]) x[8] = 0;
  if (split === "final" && call === 2) { x[4] = 0; x[7] = 1; x[8] = 1; }
  return x;
}

function plannedGroup(split, index, resetSeed) {
  assert(Object.hasOwn(families, split) && Number.isInteger(index) && index >= 0 && index < size[split],
    "scenario split and index");
  assert(typeof resetSeed === "string" && /^[a-f0-9]{64}$/.test(resetSeed), "private reset seed");
  const family = families[split][index % families[split].length];
  const reset = hash(["reset", resetSeed]).toString("hex");
  const id = `${split}-${index}`;
  return {
    manifest: {id, family: `descriptor-${family}`, reset, split, calls},
    capture(call) {
      assert(Number.isInteger(call) && call >= 0 && call < calls && calls <= caps.callsPerGroup, "scenario call cap");
      const random = hash(["rtm-environment-1", resetSeed, call]);
      // Reset-level network and auth persist across calls; the other draws are call-local.
      const shared = hash(["rtm-shared-reset-1", resetSeed]);
      const x = scenarioBits(family, split, call, [bit(random[0], 4), bit(shared[0], 5),
        bit(shared[0], 6), bit(random[0], 7), bit(random[1], 0)]);
      return Object.fromEntries(fields.map(([name, zero, one], i) => [name, x[i] ? one : zero]));
    },
    evaluate(call) {
      const captured = this.capture(call);
      const bits = fields.map(([name, , one]) => Number(captured[name] === one));
      const random = hash(["rtm-private-outcome-1", resetSeed, call]);
      const truth = outcome(bits, [0, 2, 4, 6].map(offset => random.readUInt16BE(offset)));
      const missing = random.readUInt16BE(8) < missingThreshold(truth);
      // This return belongs only to the private evaluation side.
      return {status: missing ? null : truth, truth};
    },
  };
}

function run() {
  const tests = [];
  const test = (name, fn) => { fn(); tests.push(name); };
  const seed = "a".repeat(64);
  test("descriptor families partition the cube and each split includes both categories", () => {
    assert.deepEqual(Object.values(families).flat().sort((a, b) => a - b), [...Array(16).keys()]);
    for (const split of Object.values(families)) {
      for (let index = 0; index < 4; index++) {
        assert.equal(new Set(split.map(family => bit(family, index))).size, 2);
      }
    }
  });
  test("same private reset deterministically replays, without exposing the outcome at capture", () => {
    const a = plannedGroup("train", 0, seed), b = plannedGroup("train", 0, seed);
    assert.deepEqual(a.manifest, b.manifest);
    assert.deepEqual(a.capture(1), b.capture(1));
    assert.deepEqual(a.evaluate(1), b.evaluate(1));
    assert.deepEqual(Object.keys(a.capture(1)), fields.map(row => row[0]));
    assert.notEqual(a.manifest.reset, plannedGroup("train", 1, "b".repeat(64)).manifest.reset);
    assert.equal(a.evaluate(1).truth in STATUS, true);
    assert.throws(() => a.capture(calls), /call cap/);
  });
  test("composition is absent from train and explicitly present in final", () => {
    const withheld = x => x.inputBand === "large" && x.actionShape === "two" && x.schemaClass === "scalar";
    const train = plannedGroup("train", 0, seed), final = plannedGroup("final", 0, seed);
    assert(!Array.from({length:calls}, (_, i) => train.capture(i)).some(withheld));
    assert(withheld(final.capture(2)));
  });
  test("status follows the frozen order and threshold boundary", () => {
    const x = Array(9).fill(0);
    x[6] = 1; x[5] = 1; x[1] = 1; x[0] = 1;
    assert.equal(outcome(x, [61439, 0, 0, 0]), "TRANSPORT_ERROR");
    assert.equal(outcome(x, [61440, 61439, 0, 0]), "AUTH_REJECTED");
    assert.equal(outcome(x, [61440, 61440, 49151, 0]), "INPUT_REJECTED");
    assert.equal(outcome(x, [61440, 61440, 49152, 12287]), "OTHER_ERROR");
    assert.equal(outcome(x, [61440, 61440, 49152, 12288]), "OK");
  });
  return {passed: tests.length, tests};
}

export {plannedGroup, families, size, calls, scenarioBits, outcome, outcomeMasses, outcomeThresholds, missingThreshold};
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(run(), null, 2));
}
