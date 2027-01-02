"""R6208. Cross inspection policies with unassisted field decisions."""

import numpy as np
import rtm_repair_scale_online as active

plan = active.plan
io = plan.io
PINS = plan.PINS
REG = "a7892dd10f59d5f192e1526899d344dfa551d3e8"
DEST = plan.base.data.file(6208, "match-plan")
SOURCES = (0, 1, 3, 4, 7)
READERS = (*active.policy.ARMS, "bare")


def cross(acts, margin, prob, index, grid):
    # Every reader is forced to answer on the exact same unpurchased cases.
    damp, linear = [margin[..., idx] >= 0 for idx in index]
    p = prob[:, :, [1, 0, 2, 3, 4, 5]]
    sign = (p[..., None] - 0.5) * (grid - 0.5) >= 0
    bare = np.broadcast_to(p[:, :, :1, :, None] >= 0.5, sign[:, :, :1].shape)
    choice = np.concatenate([np.stack([damp, linear], 2), sign, bare], 2)
    own = choice[:, :, :8]
    if not np.logical_or(acts == 2, acts == own).all():
        raise ValueError("Mismatch in unassisted choices")
    return acts[:, :, SOURCES] == 2, choice


def report():
    a, q, p = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6200, plan), (6203, active.policy), (6179, plan.prior.policy))
    ]
    out = {}
    for pre in plan.COHORTS:
        buy, choice = cross(
            q[pre + "_decisions"],
            q[pre + "_scores"],
            p[pre + "_prob"],
            a["index"],
            a["grid"],
        )
        out[pre + "_buy"] = buy
        out[pre + "_choice"] = choice
    return {
        "run": 6208,
        "registration": REG,
        "sources": [PINS[n] for n in (6200, 6203, 6179)],
        "readers": READERS,
        "inspectors": SOURCES,
        "layout": "Seed, model, inspector or reader, visible row, prior state. Inspected cases adopt the receipt regardless of unassisted choice. Bare has neither write nor direction correction.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
