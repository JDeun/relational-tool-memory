import {groupWithProbeLikelihood} from "./calibration-likelihood.mjs";
import {boundProbeGroup} from "./read-receipt.mjs";

export const probePolicy = Object.freeze({setting: 3 / 8, local: 1 / 16, low: 0.1, high: 0.9});
export const holdProbeDecision = Object.freeze({action: "HOLD", failProbability: null});

export function scoreProbeGroups(plan, observations) {
  const {setting, local, low, high} = probePolicy;
  let zero = 0.5, one = 0.5;
  for (const [i, group] of plan.entries()) {
    const verified = observations[i];
    const failed = group.supports.reduce((sum, job, j) => sum + (Number(verified[j].failed) ^ job.normalization), 0);
    const probe = Number(verified.at(-1).failed);
    zero *= groupWithProbeLikelihood(group.supports.length, failed, probe, setting, local);
    one *= groupWithProbeLikelihood(group.supports.length, group.supports.length - failed, probe, setting, local);
  }
  const failProbability = one / (zero + one);
  const action = failProbability <= low ? "PROCEED" : failProbability >= high ? "SKIP" : "HOLD";
  return {action, failProbability};
}

export function verifiedProbeDecision(plan, envelopes, trustKey) {
  const workers = plan.map(group => JSON.stringify([group.worker, group.revision]));
  const jobIds = plan.flatMap(({supports, probe}) => [...supports, probe].map(job => job.id));
  if (!plan.length || envelopes.length !== plan.length || new Set(jobIds).size !== jobIds.length ||
    new Set(workers).size !== workers.length) return holdProbeDecision;
  const verified = plan.map((group, i) => boundProbeGroup(group, envelopes[i], trustKey));
  return verified.every(Boolean) ? scoreProbeGroups(plan, verified) : holdProbeDecision;
}
