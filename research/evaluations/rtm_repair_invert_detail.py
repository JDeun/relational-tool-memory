"""R6182. Diagnostic budget, ignored reversals, and fixed cost gates."""

import numpy as np
import rtm_repair_invert_score as score

policy = score.policy
io = score.io
PINS = score.PINS
DEST = policy.data.file(6182, "invert-detail")


def criteria(avg, full):
    cost = avg[..., 0, 2]
    err = avg[..., 0, 3]
    worst = full[..., 0, 2].max(2)
    advantage = avg[..., 2:, 2].min(-1) - cost
    gates = np.stack(
        [cost <= 0.13 + 1e-12, err <= 0.05 + 1e-12, worst <= 0.14 + 1e-12], -1
    )
    return {
        "advantage": advantage,
        "gates": gates,
        "success": gates[0].all(-1),
        "distinct": gates[0].all(-1) & (advantage[0] >= 0.005 - 1e-12),
    }


def report():
    z = io.load(score.DEST, PINS[6181])
    ignored = np.array(
        [
            [z[pre + str(rev) + "ignore"] for rev in (0, 1)]
            for pre in policy.base.COHORTS
        ]
    )
    avg = z["avg"]
    ignore = ignored[..., 0] + 0.04 * ignored[..., 1]
    return {
        "run": 6182,
        "registration": policy.REG,
        "source": PINS[6181],
        "layout": "Ignore costs for each direction. Gates prefix, path count, seed, backbone, then gain, direction, worst cost. Only prefix 12 decides success. Advantage versus best external and direct.",
    }, {
        **criteria(avg, z["value"]),
        "ignore": ignore,
        "loss": avg[..., 0, 2] - z["floor"][None, :, None, None],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
