"""R6214. Score unassisted choices and their disagreement mass at every state."""

import numpy as np
import rtm_repair_quota_plan as rule

io = rule.io
PINS = rule.PINS
kernel = rule.active.kernel
DEST = rule.plan.base.data.file(6214, "quota-risk")
COMPARE = (4, 7)


def metrics(choice, fail, row):
    # Disagreement wins are joint masses before conditioning on disagreement.
    cost = fail[:, 0, None] + choice * (fail[:, 1] - fail[:, 0])[:, None]
    result = list(cost.sum(1))
    result.append(np.zeros(choice.shape[-1]))
    for other in COMPARE:
        diff = choice[other] != choice[0]
        result.extend([row @ diff, (diff * (row[:, None] - cost[0])).sum(0)])
    free = np.stack(result, -1)
    bought = np.zeros_like(free)
    bought[:, :9] = fail[:, 2].sum()
    bought[:, 9] = 1
    return np.stack([free, bought])


def report():
    a = io.load(rule.DEST, PINS[6213])
    x = io.load(rule.match.DEST, PINS[6208])
    p, s, b = kernel.prepare()
    out = {}
    for pre in rule.plan.COHORTS:
        choice = x[pre + "_choice"]
        w = s[pre + "_weight"] / 3
        grid = a["grid"]
        tr = kernel.transfers(grid, p[pre + "_witness"], 0.02)
        k = np.empty((2, 2, 129, 129))
        r = np.empty((2, 2, 2, 2, 129, 14))
        for d in (0, 1):
            event = kernel.receipts(pre, b, w[:, ::-1] if d else w)
            fail, mass = event
            for j, i in np.ndindex(2, 2):
                r[d, :, j, i] = metrics(choice[j, i], fail, mass[0])
            for pay in (0, 1):
                actions = np.full((len(w), len(grid)), 2 * pay, np.uint8)
                k[d, pay] = kernel.transition(actions, grid, event, tr)[0]
        np.testing.assert_allclose(k[0, 0], k[1, 0], atol=1e-12, rtol=0)
        out[pre + "_kernel"] = k
        out[pre + "_reward"] = r
    return {
        "run": 6214,
        "registration": rule.REG,
        "sources": [PINS[n] for n in (6213, 6208, 6193, 6175, 6180)],
        "layout": "Direction, purchase, optional seed and model, state. Kernel ends with next state. Reward ends with nine failure masses, purchase, disagreement and internal win masses against logistic, then against calibrated counts.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
