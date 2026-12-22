"""R7760. Repeat exactly the prior equal-risk and differential-risk score gates."""

import numpy as np
import rtm_repair_memoallocation_score as equal
import rtm_repair_memoallocshift_policy as p
import rtm_repair_memoriskvalue_score as risk

io, PINS = p.io, p.PINS
LOCK = "LOCK7759"
COMMIT = "COMMIT7759"
DEST = p.file(7760, "score")


def evaluate(z, test):
    a = equal.evaluate(z, test["vote"])
    b = risk.evaluate(z, test)
    for col in [0, 1]:
        np.testing.assert_allclose(
            a["groups"][..., :3, col + 1],
            b["groups"][0, 0, ..., col],
            rtol=0,
            atol=1e-13,
        )
    return dict(**a, **{"risk" + key: v for key, v in b.items()})


def report():
    if LOCK != PINS[7759]:
        raise ValueError("Altered schedule")
    return {
        "run": 7760,
        "registration": p.REG,
        "sources": [PINS[7756], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Equal-risk fields match R7747. Fields prefixed risk are the R7751 comparisons. Reconcile all overlapping conditions.",
    }, evaluate(io.load(p.DEST, LOCK), io.load(p.src.file(7756, "policy"), PINS[7756]))


if __name__ == "__main__":
    io.save(DEST, *report())
