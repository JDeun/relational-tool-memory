"""R7924. Precompute four recheck schedules across an independent early/late grid."""

import numpy as np
import rtm_repair_memomasknumskip_policy as parent
from rtm_repair_memoparallel_history import schedule

io, PINS, src = parent.io, parent.PINS, parent.src
REG = "72ea48fbf91335aed028318863956a998cb34183"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoparalleldecay-{label}.json"
    )


DEST = file(7924, "policy")
GRID = np.array([0, 0.1, 0.2, 0.3, 0.45])
NAMES = ("quarter", "recent", "pooled", "mean")
RATES = parent.audit.RATES


def policy(base):
    cost = base["cost"]
    np.testing.assert_array_equal(cost, np.array([17, 70]) / 256)
    np.testing.assert_array_equal(base["rates"], RATES)
    old, current = (a.ravel() for a in np.meshgrid(GRID, GRID, indexing="ij"))
    return dict(
        cost=cost,
        rates=RATES,
        old=old,
        current=current,
        **schedule(cost, RATES, old, current),
    )


def report():
    return {
        "run": 7924,
        "registration": REG,
        "sources": [PINS[7909]],
        "policies": NAMES,
        "layout": "Fixed original rate pairs, 25 early x recent recheck pairs, four rules, replacement, swap. Earlier eight audits weighted 1/4 in the first rule.",
    }, policy(io.load(parent.DEST, PINS[7909]))


if __name__ == "__main__":
    io.save(DEST, *report())
