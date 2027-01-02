"""R6458. Does selective sign reversal repair enough agreement errors?"""

import numpy as np
import rtm_repair_odd_policy as policy

io = policy.io
PINS = policy.PINS
core = policy.core
DEST = policy.file(6458, "score")
FREEZE = "e607550edcd8cfadc27cea298097e220c436648a"


def gates(rate, yes, no):
    j = policy.PRIMARY
    gain = rate[:, :, j] - rate[:, :, 0]
    gap = yes[:, :, 3] - yes[:, :, 0]
    recovery = yes[:, :, j] - yes[:, :, 0]
    valid = np.stack(
        [
            gain >= 0.001 - 1e-12,
            recovery >= gap * 0.5 - 1e-12,
            abs(no[:, :, j] - no[:, :, 0]) <= 1e-12,
        ],
        -1,
    )
    controls = np.stack(
        [rate[:, :, 1], rate[:, :, policy.EXT].max(2), rate[:, :, policy.MATCH].max(2)],
        -1,
    )
    margin = rate[:, :, j, :, None] - controls
    unique = margin >= np.array([0.03, 0.01, 0.01]) - 1e-12
    return {
        "gain": gain,
        "gap": gap,
        "recovery": recovery,
        "valid": valid,
        "controls": controls,
        "margin": margin,
        "unique": unique,
        "adopt": np.array([valid.all(), unique.all()]),
    }


def report():
    p = io.load(policy.DEST, PINS[6457])
    y = io.load(core.DEST, PINS[6452])
    _, _, orig, c = core.inputs()
    choice = p["choice"].reshape(*p["choice"].shape[:-1], 2, 512, 4)
    np.testing.assert_array_equal(choice[:, :, :30], orig)
    yes = p["agree"].reshape(2, 512, 4)
    parts = [
        core.scores(choice, y["topic"], c * mask[..., None] * 2)[0]
        for mask in (yes, ~yes)
    ]
    rate, ticket, draw = core.scores(choice, y["topic"], c)
    np.testing.assert_allclose(sum(parts) * 0.5, rate, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rate[:, :, :30], y["rate"], rtol=0, atol=1e-12)
    return {
        "run": 6458,
        "registration": policy.REG,
        "freeze": FREEZE,
        "sources": [PINS[k] for k in (6441, 6445, 6448, 6451, 6452, 6457)],
        "layout": "Same dimensions as R6452. Agree and conflict refer to action recommendations. Valid columns: average gain, half-recovery and conflict preservation. Unique columns: off, strongest direct, strongest fixed at <=1.5 reads. Adopt entries: recovery, unique gain.",
    }, {
        "rate": rate,
        "agree": parts[0],
        "conflict": parts[1],
        "ticket": ticket,
        "draw": draw,
        **gates(rate, *parts),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
