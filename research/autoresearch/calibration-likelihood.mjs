import {calls, marginal, pattern, shared} from "./partial-dependence-model.mjs";

const separateCalls = calls - shared;

// When the first two votes disagree, the first has either sign with equal probability.
export function tripletProbabilities(setting, local) {
  const differentSettings = marginal(setting, marginal(setting, local));
  const disagreement = 2 * local * (1 - local);
  const crossDisagreement = (1 - local) ** 2 * differentSettings + local ** 2 * (1 - differentSettings);
  return [disagreement, crossDisagreement, 1 - disagreement - crossDisagreement];
}

export function oneLikelihood({group, separate}, setting, local) {
  const same = pattern(shared - group, shared, local);
  const inverted = pattern(group, shared, local);
  return ((1 - setting) * same + setting * inverted) *
    pattern(separateCalls - separate, separateCalls, marginal(setting, local));
}
