import {recordingNoise as noise} from "./dependence-fixtures.mjs";

export const priorCopy = 0.5;

export function lineagePattern(bits) {
  const first = bits.slice(0, 8), remaining = bits.slice(8);
  const unanimous = first.every(value => value === first[0]);
  const match = (guess, actual) => guess === actual ? 1 - noise : noise;
  const likelihoods = [0, 1].map(y => ({
    perCall: bits.reduce((weight, bit) => weight * match(bit, y), 1),
    copied: unanimous ? remaining.reduce((weight, bit) => weight * match(bit, y), match(first[0], y)) : 0,
  }));
  const probability = scores => scores[1] / (scores[0] + scores[1]);
  const independent = probability(likelihoods.map(item => item.perCall));
  const copied = unanimous ? probability(likelihoods.map(item => item.copied)) : null;
  const mixture = probability(likelihoods.map(item => priorCopy * item.copied + (1 - priorCopy) * item.perCall));
  return {likelihoods, independent, copied, heuristic: copied ?? independent, mixture};
}
