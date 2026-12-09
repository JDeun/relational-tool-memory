import {calls, marginal, pattern, shared} from "./partial-dependence-model.mjs";

const separateCalls = calls - shared;

// When the first two votes disagree, the first has either sign with equal probability.
export function tripletProbabilities(setting, local) {
  const differentSettings = marginal(setting, marginal(setting, local));
  const disagreement = 2 * local * (1 - local);
  const crossDisagreement = (1 - local) ** 2 * differentSettings + local ** 2 * (1 - differentSettings);
  return [disagreement, crossDisagreement, 1 - disagreement - crossDisagreement];
}

export function groupLikelihood(size, errors, setting, local) {
  return (1 - setting) * pattern(errors, size, local) + setting * pattern(size - errors, size, local);
}

export function groupWithProbeLikelihood(size, errors, failedProbe, setting, local) {
  return (1 - setting) * pattern(errors, size, local) * pattern(failedProbe, 1, local) +
    setting * pattern(size - errors, size, local) * pattern(1 - failedProbe, 1, local);
}

export function oneLikelihood({group, separate}, setting, local) {
  return groupLikelihood(shared, shared - group, setting, local) *
    pattern(separateCalls - separate, separateCalls, marginal(setting, local));
}
