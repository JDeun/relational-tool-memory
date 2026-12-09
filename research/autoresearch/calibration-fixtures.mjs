import assert from "node:assert/strict";
import {allBits, calls, distribution, marginal, ones, pattern, shared, sharedBits} from "./partial-dependence-model.mjs";

const independentCalls = calls - shared;

export function disagreementMass(calibration, settingRate, q) {
  const mass = [0, 0, 0, 0];
  for (const jobs of calibration) {
    assert.equal(jobs.length, 3);
    for (const {normal, drifted} of jobs) {
      assert.equal(normal, jobs[0].normal);
      assert.equal(drifted, normal ^ 1);
    }
    for (let settings = 0; settings < 4; settings++) {
      for (let local = 0; local < 8; local++) {
        const votes = jobs.map(({normal, drifted}, i) => {
          const settingError = (settings >> (i === 2 ? 1 : 0)) & 1;
          return (settingError ^ ((local >> i) & 1)) ? drifted : normal;
        });
        const cell = 2 * (votes[0] ^ votes[1]) + (votes[0] ^ votes[2]);
        mass[cell] += pattern(ones[settings], 2, settingRate) * pattern(ones[local], 3, q) / calibration.length;
      }
    }
  }
  const near = (a, b) => assert(Math.abs(a - b) < 1e-12);
  near(mass.reduce((sum, value) => sum + value, 0), 1);
  near(mass[2] + mass[3], 2 * q * (1 - q));
  const m = marginal(settingRate, q);
  near(mass[1] + mass[3], 2 * m * (1 - m));
  return mass;
}

export function testCells(physical, settingRate, local) {
  const masses = physical.map(row => distribution(row, settingRate, local).observed);
  const cells = Array.from({length: shared + 1}, (_, group) =>
    Array.from({length: independentCalls + 1}, (_, separate) => ({group, separate, outcomeMass: [0, 0]})));
  for (let bits = 0; bits <= allBits; bits++) {
    const group = ones[bits & sharedBits];
    const cell = cells[group][ones[bits] - group];
    for (const [y, values] of masses.entries()) cell.outcomeMass[y] += values[bits] / 2;
  }
  return cells.flat();
}
