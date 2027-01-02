"""R6506. Independently enumerate signs and recovery under the selected gate."""

import numpy as np
import rtm_repair_recheck_score as score
from test_repair_recheck_reference import reference

policy = score.policy
io = policy.io
PINS = policy.PINS
DEST = policy.match.file(6506, "verify")


def report():
    key, u, sign, c = score.core.inputs()
    y = io.load(score.DEST, PINS[6505])
    query = io.load(policy.DEST, PINS[6504])["inspect"]
    methods = (0, 1, 7)
    error = np.empty((2, 3, 3, 2, 2, 4))
    for m, e, j, s in np.ndindex(2, 3, 3, 2):
        r = methods[j]
        want = reference(
            sign[m, s, 0],
            key["off"][m],
            key["gate"][m, 0],
            u["topic"],
            c,
            query[m, r],
            score.ERROR[e],
        )
        error[m, e, j, s] = abs(want - y["values"][m, e, r, s, 0])
    np.testing.assert_allclose(error, 0, atol=1e-12, rtol=0)
    # Reference visits every sign, including damage branches with zero probability.
    cost = y["values"][..., 2:].mean(-1)
    gap = abs(cost[:, :, 1:3] - cost[:, :, :1])
    np.testing.assert_allclose(gap, 0, atol=1e-12, rtol=0)
    return {
        "run": 6506,
        "registration": policy.match.REG,
        "freeze": score.core.score.FREEZE,
        "sources": [PINS[n] for n in (6441, 6462, 6466, 6469, 6470, 6498, 6504, 6505)],
        "rules": [policy.RULES[i] for i in methods],
        "layout": "Absolute errors for internal actions by model, damage, rule, seed, population and outcome. Accept flags are action benefit, report protection and unique margin at 40 percent corruption, all conditions.",
    }, {
        "error": error,
        "gap": gap,
        "accept": np.r_[y["check"].all((0, 1, 2)), y["unique"][:, 2, 0].all()],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
