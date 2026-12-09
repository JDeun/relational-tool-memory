import assert from "node:assert/strict";

export const shared = 8;
export const calls = 11;
export const sharedBits = (1 << shared) - 1;
export const allBits = (1 << calls) - 1;
const settings = [sharedBits, 1 << 8, 1 << 9, 1 << 10];
export const ones = [0];
for (let bits = 1; bits <= allBits; bits++) ones.push(ones[bits >> 1] + (bits & 1));

export const marginal = (rho, q) => rho * (1 - q) + (1 - rho) * q;
export const pattern = (errors, size, rate) => rate ** errors * (1 - rate) ** (size - errors);
export const probability = odds => odds / (1 + odds);
export const likelihoodRatio = (yes, count, error) => ((1 - error) / error) ** (2 * yes - count);
export const brier = (p, y) => 2 * (p - y) ** 2;

export function groupRatio(yes, rho, q) {
  const a = pattern(shared - yes, shared, q);
  const b = pattern(yes, shared, q);
  return ((1 - rho) * a + rho * b) / ((1 - rho) * b + rho * a);
}

// The data distribution sums explicit worker and job fault assignments.
export function distribution({normal, drifted}, settingRate, q) {
  const observed = new Float64Array(allBits + 1);
  const audited = new Float64Array(allBits + 1);
  for (let workers = 0; workers < 1 << settings.length; workers++) {
    const workerMass = pattern(ones[workers], settings.length, settingRate);
    const workerBits = settings.reduce((bits, mask, i) => workers & (1 << i) ? bits | mask : bits, 0);
    for (let local = 0; local <= allBits; local++) {
      const errors = (workerBits ^ local) & (normal ^ drifted);
      const bits = normal ^ errors;
      const mass = workerMass * pattern(ones[local], calls, q);
      observed[bits] += mass;
      if (workers & 1) audited[bits] += mass / settingRate;
    }
  }
  for (const masses of [observed, audited]) {
    assert(Math.abs(masses.reduce((total, mass) => total + mass, 0) - 1) < 1e-12);
  }
  return {observed, audited};
}

export function majorityRate(settingRate, localRate) {
  const localMajorityWrong = ones.slice(0, sharedBits + 1).reduce((sum, count) =>
    sum + (count > shared / 2 ? pattern(count, shared, localRate) : 0), 0);
  const localMajorityTie = ones.slice(0, sharedBits + 1).reduce((sum, count) =>
    sum + (count === shared / 2 ? pattern(count, shared, localRate) : 0), 0);
  return marginal(settingRate, localMajorityWrong / (1 - localMajorityTie));
}

export function physicalOutcomes(cases) {
  return [0, 1].map(outcome => {
    const matching = cases.filter(row => row.outcome === outcome);
    assert.equal(matching.length, cases.length / 2);
    const bitPattern = (support, key) => support.reduce((bits, row, i) => bits | row[key] << i, 0);
    const [first, ...others] = matching.map(({support}) => ({
      normal: bitPattern(support, "normal"), drifted: bitPattern(support, "drifted"),
    }));
    for (const row of others) assert.deepEqual(row, first);
    return first;
  });
}
