"""R6363. Remaining headroom for deciding between the same two actions."""

import numpy as np
import rtm_repair_dual_utility as utility

select = utility.select
io = select.io
PINS = select.PINS
DEST = select.data.file(6363, "regret")


def report():
    v = io.load(utility.DEST, PINS[6361])
    z = io.load(select.DEST, PINS[6360])
    delta = v["conditional"][:, 0] - v["conditional"][:, 1]
    prob = z["probability"][:, None, None, None, :, None]
    ceiling = (v["conditional"][:, :2].max(1) * prob).sum(-2)
    false = (np.maximum(-delta, 0) * z["audit"] * prob).sum(-2)
    missed = (np.maximum(delta, 0) * ~z["audit"] * prob).sum(-2)
    best = v["value"][:, :2].max(1)
    gap = ceiling - v["value"][:, 3]
    np.testing.assert_allclose(gap, missed + false, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ceiling - best, gap + v["delta"], rtol=0, atol=1e-12)
    if (ceiling < best - 1e-12).any():
        raise ValueError("Information bound violated")
    return {
        "run": 6363,
        "registration": select.REG,
        "sources": [PINS[6360], PINS[6361]],
        "layout": "Label-informed selection between the two frozen actions at each seen history. The ceiling cannot change which current request is prioritized. Losses separate unnecessary audits and missed audits.",
    }, {
        "ceiling": ceiling,
        "room": ceiling - best,
        "regret": gap,
        "false": false,
        "missed": missed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
