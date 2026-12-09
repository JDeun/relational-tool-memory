import {issueReadReceipt} from "./read-receipt.mjs";

const supportCounts = [2, 1, 1, 1, 1];

export function probePlan(family, i, {trace}) {
  const batch = `${family}-batch-${i}`;
  const contract = `${family}/read/v1`;
  const job = (role, id, captured) => ({role, id, batch, contract, ...captured});
  let offset = 0;
  return supportCounts.map((size, j) => {
    const supports = trace.supports.slice(offset, offset + size).map((row, k) => job("support", `s-${j}-${k}`, row));
    offset += size;
    return {worker: `worker-${j}-incarnation-1`, revision: "settings-1", supports,
      probe: job("probe", `p-${j}`, trace.probes[j])};
  });
}

export const signed = (job, state, drift, key) =>
  issueReadReceipt(job, state, Boolean(drift ? job.drifted : job.normal), key);

export const probeSchedule = (plan, i, key) => plan.map((group, j) =>
  [...group.supports, group.probe].map(job => signed(job, group, (i + j) % 2, key)));
