"""R6220. Score choices and the best possible action given only visible row and k."""

import numpy as np
import rtm_repair_axis_mass as mass

plan = mass.plan
io = plan.io
PINS = plan.PINS
DEST = plan.rule.plan.base.data.file(6220, "axis-risk")


def costs(normal, weights, choices):
    # P(row, prior state, true side). Reversed convention swaps the fault.
    law = np.stack([normal, normal[:, ::-1]])
    pop = np.einsum("...dk,dnr->...nkr", weights, law)
    best = pop.min(-1)
    limit = 0.035 + best.sum((-2, -1))
    row_tie = np.abs(normal[:, 0] - normal[:, 1]) < 1e-15
    # First isolate a tied prior. Of remaining states separate row ties.
    group = np.where(
        np.arange(weights.shape[-1]) == weights.shape[-1] // 2,
        0,
        np.where(row_tie[:, None], 1, 2),
    )
    signed = pop[..., 1] - pop[..., 0]
    contributions = []
    for c in (0, 1, 2):
        d = signed * (group == c)
        # An answer of 0 has excess max(d,0); 1 has max(-d,0).
        loss = np.maximum(d, 0).sum((-2, -1))[..., None, None, None] - np.einsum(
            "tenk,ijank->teija", d, choices, optimize=True
        )
        contributions.append(loss)
    extra = np.stack(contributions, -1)
    return limit, extra, limit[..., None, None, None] + extra.sum(-1)


def report():
    a, b, c, s = [
        io.load(m.DEST, PINS[n])
        for n, m in (
            (6218, plan),
            (6208, plan.rule.match),
            (6219, mass),
            (6175, plan.rule.plan.prior.source),
        )
    ]
    result = []
    for h, pre in enumerate(plan.rule.plan.COHORTS):
        y = np.concatenate([b[pre + "_choice"], a[pre + "_choice"]], 2)
        result.append(costs(s[pre + "_weight"].sum(-1) / 3, c["mass"][:, :, h], y))
    floor, extra, cost = [np.stack(z, 2) for z in zip(*result, strict=True)]
    return {
        "run": 6220,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6218, 6208, 6219, 6175)],
        "readers": plan.READERS,
        "layout": "Timing, environment, cohort, seed, model, reader. Excess cost over optimal action separated into k=64, row tie with k unequal, and remaining. Floor has no seed, model or reader.",
    }, {"floor": floor, "excess": extra, "cost": cost}


if __name__ == "__main__":
    io.save(DEST, *report())
