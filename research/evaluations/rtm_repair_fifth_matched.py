"""R6327. Post-hoc matched external stress comparison with the same 32 audits."""

import numpy as np
import rtm_repair_fifth_budget as budget
import rtm_repair_fifth_check as check

dep = budget.dep
score = dep.score
policy = dep.policy
PINS = budget.PINS
io = budget.io
DEST = policy.file(6327, "matched")
FIRST = (0, 4, 5, 6, 7, 8, 9)
RULES = ("own", "direct", "subtract", "half")


def report():
    x = io.load(policy.DEST, PINS[6316])
    z = io.load(score.world.DEST, PINS[6317])
    t = io.load(budget.switch.DEST, PINS[6324])
    b = io.load(budget.DEST, PINS[6325])
    prob = t["probability"][1]
    rates = t["rates"]
    out = np.empty((2, 2, len(FIRST), len(RULES), 8, 3))
    for i, j, arm in np.ndindex(2, 2, len(FIRST)):
        k = FIRST[arm]
        choice = x["choice"][i, j, k]
        mass, err, _ = score.states(z, choice)
        p = np.concatenate(
            [
                x["confidence"][i, j, k][None],
                np.where(choice == 0, x["direct"][i, j], 1 - x["direct"][i, j]),
            ]
        )
        for e in range(3):
            law = mass[e]
            base = err[e] * law
            amount = law.sum(-1)
            for n, conf in enumerate(p):
                points = []
                for estimate in (1 / 16, 1 / 8):
                    priority = dep.posterior(conf, estimate)
                    allocation = score.inclusion(priority, law)
                    # For a fixed priority, mass of error moves from
                    # unchanged to changed as the joint probability rises.
                    slope = (amount * (allocation[..., 1] - allocation[..., 0])).sum()
                    value = 1 - base.sum() + (allocation * base).sum()
                    points.append(value + slope * (rates - 1 / 16))
                    last = base + amount[..., None] * np.array([-1, 1]) / 16
                    np.testing.assert_allclose(
                        points[-1][3],
                        check.maximum(priority, law, last),
                        atol=1e-11,
                        rtol=0,
                    )
                out[i, j, arm, n, :, e] = (1 - prob) * points[0] + prob * points[1]
    np.testing.assert_allclose(
        out[:, :, 0, 0], b["values"][:, :, :, 3], rtol=0, atol=1e-11
    )
    avg = out.mean(-1)
    best = np.maximum(avg[:, :, 2:].max((2, 3)), avg[:, :, 0, 1:].max(2))
    return {
        "run": 6327,
        "postHoc": PINS[6325],
        "sources": [PINS[i] for i in (6316, 6317, 6324, 6325)],
        "first": [policy.old.ARMS[i] for i in FIRST],
        "priority": RULES,
        "layout": "Same 32 historical observations and switching rule. Model, seed, first choice method, priority estimate, joint rate and world. Best includes direct priority after internal first choice. Maxima are comparisons, not an executable oracle.",
    }, {"rates": out, "external": best, "difference": avg[:, :, 0, 0] - best}


if __name__ == "__main__":
    io.save(DEST, *report())
