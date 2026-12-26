"""R6218. Isolate confidence scaling from selecting a learned direction."""

import numpy as np
import rtm_repair_quota_detail as base

REG = "dadcde18df9e9589e3e09749c3eba1558d420cfe"
rule = base.rule
active = rule.active
io = rule.io
PINS = rule.PINS
DEST = rule.plan.base.data.file(6218, "axis-plan")
READERS = (*rule.match.READERS, "hard", "debias", "opposed")


def select(score, off, idx, grid):
    sign = np.sign(grid - 0.5)
    high = score[..., -1:]
    low = score[..., :1]
    hard = np.where(sign > 0, high, np.where(sign < 0, low, off[..., None]))
    debias = score[..., idx] - off[..., None]
    contrast = (high - low) * sign
    return np.stack([hard >= 0, debias >= 0, contrast >= 0], 2)


def report():
    a, q, p, x = [
        io.load(m.DEST, PINS[n])
        for n, m in (
            (6200, rule.plan),
            (6203, active.policy),
            (6188, active.policy.writes),
            (6208, rule.match),
        )
    ]
    out = {}
    for pre in rule.plan.COHORTS:
        off = p[pre + "_control"][..., 1]
        y = select(q[pre + "_scores"], off, a["index"][0], a["grid"])
        np.testing.assert_array_equal(
            y[:, :, 0, :, 64], x[pre + "_choice"][:, :, 8, :, 64]
        )
        out[pre + "_choice"] = y
    return {
        "run": 6218,
        "registration": REG,
        "sources": [PINS[n] for n in (6200, 6203, 6188, 6208)],
        "layout": "Seed, model, new read (hard, debias, opposed), observed row, prior state. The final two controls access an extra readout.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
