import assert from "node:assert/strict";
import {outcome, outcomeThresholds} from "./freeze-environment-v1.mjs";

export const drawMass = 65536n;
export const outcomeMass = drawMass ** 4n;
export const bits = (value, width) => Array.from({length: width}, (_, i) => value >> i & 1);
export const sum = values => values.reduce((total, value) => total + value, 0n);

// Only which side of each threshold the independent draw falls on matters.
const outcomes = Array.from({length: 16}, (_, mask) => {
  const sides = bits(mask, 4);
  return {
    draw: sides.map((high, i) => high ? outcomeThresholds[i] : 0),
    mass: outcomeThresholds.reduce((n, threshold, i) =>
      n * (sides[i] ? drawMass - BigInt(threshold) : BigInt(threshold)), 1n),
  };
});
assert.equal(sum(outcomes.map(event => event.mass)), outcomeMass);

export function outcomeCounts(x) {
  const classes = new Map();
  for (const {draw, mass} of outcomes) {
    const label = outcome(x, draw);
    classes.set(label, (classes.get(label) ?? 0n) + mass);
  }
  assert.equal(sum([...classes.values()]), outcomeMass);
  return classes;
}

export function fraction(numerator, denominator) {
  assert(denominator > 0n);
  let a = numerator < 0n ? -numerator : numerator, b = denominator;
  while (b) [a, b] = [b, a % b];
  return {numerator: String(numerator / a), denominator: String(denominator / a),
    value: Number(numerator) / Number(denominator)};
}
