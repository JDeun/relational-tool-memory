import assert from "node:assert/strict";
import {outcomeMasses} from "./freeze-environment-v1.mjs";
import {STATUS} from "./outcome-transfer-v0.1.mjs";

export const mass = 65_536;
export const probeBits = Object.freeze([0, 1, 1, 0, 0, 0, 0, 1, 1]);
const labels = Object.keys(STATUS);
const ok = labels.indexOf("OK"), rejected = labels.indexOf("INPUT_REJECTED"), other = labels.indexOf("OTHER_ERROR");
export const observedClasses = Object.freeze([ok, rejected, other, null]);

export function laws(x) {
  const base = outcomeMasses(x).map(p => p * mass);
  const shifted = base.slice();
  if (x[1] === x[2] && x[4] === 0 && x[7] === 1 && x[8] === 1) {
    assert.equal(base[rejected], 0);
    for (const id of [ok, other]) {
      const moved = 3 * base[id] / 4;
      shifted[id] -= moved;
      shifted[rejected] += moved;
    }
  }
  assert(shifted.every(value => Number.isSafeInteger(value) && value >= 0));
  assert.equal(shifted.reduce((sum, value) => sum + value, 0), mass);
  return [base, shifted];
}

export function visibleLaw(row) {
  const known = row.map((m, id) => m / mass * (id === ok ? 15 / 16 : 3 / 4));
  assert.equal(known.reduce((sum, p, id) => observedClasses.includes(id) ? sum : sum + p, 0), 0);
  return [known[ok], known[rejected], known[other], 1 - known.reduce((sum, p) => sum + p, 0)];
}
