"""R6242. Joint evolution of a tool belief and one inspection in each block."""

import numpy as np
import rtm_repair_timing_plan as plan

train = plan.train
fresh = plan.fresh
io = train.io
PINS = train.PINS
DEST = train.data.file(6242, "timing-kernel")


def measured(buy, choice, fail, row):
    # Expected cost for each state after the current observation becomes visible.
    out = np.empty((129, *choice.shape[:3]))
    for index, sl in enumerate((slice(0, 64), slice(64, 65), slice(65, 129))):
        error = np.where(choice[..., index, :], fail[:, 1], fail[:, 0])
        free = ~buy[:, sl]
        out[sl] = np.einsum("ijan,nk->kija", error, free, optimize=True)
        out[sl] += (buy[:, sl].T @ (fail[:, 2] + 0.04 * row))[:, None, None, None]
    return out


def build(pre, q, x, z, r):
    k = np.zeros((3, 3, 2, 4, 2, 129, 2, 129))
    cost = np.empty((3, 3, 2, 4, 2, 129, 2, 2, len(fresh.policy.READERS)))
    rate = np.zeros((3, 3, 2, 4, 2, 129))
    for j in range(3):
        ids = z[pre + "_tool"] == j
        w = z[pre + "_w"][ids]
        choices = x[pre + "_choice"][..., ids]
        tr = fresh.process.transfers(train.G, x[pre + "_p"][ids], 0.02)
        for d in (0, 1):
            size = len(w)
            fail, mass = fresh.condition(j, z, w[:, ::-1] if d else w)
            # Count only the purchased paths in the paid kernel.
            purchase = np.stack([np.zeros(size), mass[1], mass[2]])
            free = r[pre + "_kernel"][0, j, d, 0]
            for arm, t in np.ndindex(3, 4):
                idx = arm, j, d, t
                buy = q[pre + "_buy"][arm, t, ids]
                last = int(t == 3)
                rate[idx][1] = buy.T @ mass[0]
                k[idx][0, :, last] = free
                k[idx][1, :, last] = paid_kernel(buy, purchase, tr)
                k[idx][1, :, 1] += (~buy).T.dot(mass[0])[:, None] * free
                cost[idx][0] = r[pre + "_cost"][j, d, 0]
                cost[idx][1] = measured(buy, choices, fail, mass[0])
    np.testing.assert_allclose(k.sum((-1, -2)), 1, atol=1e-11, rtol=0)
    return k, cost, rate


def paid_kernel(buy, mass, tr):
    low, fraction = tr
    k = buy.shape[-1]
    result = np.zeros((k, k))
    for seen in (1, 2):
        prob = buy * mass[seen, :, None]
        index = low[seen] + np.arange(k) * k
        for step, weight in enumerate((1 - fraction[seen], fraction[seen])):
            result += np.bincount(
                (index + step).ravel(), weights=(prob * weight).ravel(), minlength=k * k
            ).reshape(k, k)
    return result


def report_for(run, registration, source, source_run):
    q, x, z, r = [
        io.load(m.DEST, PINS[n])
        for n, m in (
            (source_run, source),
            (6226, fresh.policy),
            (6227, fresh.actions),
            (6228, fresh),
        )
    ]
    out = {}
    for pre in train.data.COHORTS:
        out[pre + "_kernel"], out[pre + "_cost"], out[pre + "_rate"] = build(
            pre, q, x, z, r
        )
    return {
        "run": run,
        "registration": registration,
        "sources": [PINS[n] for n in (source_run, 6226, 6227, 6228)],
        "layout": "Method, tool, true direction, position, available, state. Kernel ends in next available and state. Costs end in seed, model, reader. Rate equals expected purchases.",
    }, out


def report():
    return report_for(6242, train.REG, plan, 6241)


if __name__ == "__main__":
    io.save(DEST, *report())
