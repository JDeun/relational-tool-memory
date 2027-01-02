"""R7131. Check every intervention against independent inner products and counts."""

import numpy as np
import rtm_repair_orientuse_score as score
from rtm_repair_orientuse_check import rebuild
from rtm_repair_orientuse_counts import totals

p = score.p
io, PINS = p.io, p.PINS
DEST = p.file(7131, "verify")


def usage(index, c, q, live):
    slots = index[:, :2] @ np.array([2, 1])
    calls = np.stack([live[..., slots == i].sum(-1) for i in range(16)], -1)
    past = np.zeros_like(calls)
    past[:, :, :, 2:5] = 1
    past[:, :, :, 5] = (c <= 0)[:, None, None, :]
    past[:, :, :, 6:10] = 1
    past[:, :, :, 10] = (q <= 0.5 + 1e-12)[:, None, None, :]
    if calls[:, :, :, 0].any() or not ((calls + past)[:, :, :, 1:] == 1).all():
        raise ValueError("Invalid inspection budget")
    return calls, past


def check(data, fixed, policy, result, passed, fresh):
    alpha = io.load(p.fit.DEST, PINS[7126])["alpha"]
    q, state, live, decision = rebuild(data, fixed, alpha, fresh)
    error = abs(q - policy["q"]).max()
    if error > 1e-10:
        raise ValueError("Incorrect orientation probability")
    for k, x in (("state", state), ("live", live), ("decision", decision)):
        if not np.array_equal(x, policy[k]):
            raise ValueError(f"Incorrect {k}")
    calls, past = usage(data["index"], policy["conflict"], q, live)
    alt = totals(decision, state, data["index"], passed)
    if set(alt) != set(result) or any(
        not np.array_equal(x, result[k]) for k, x in alt.items()
    ):
        raise ValueError("Different integer counts")
    return {
        "matched": np.array(decision.size),
        "qError": np.array(error),
        "live": calls,
        "past": past,
        "both": alt["both"],
    }


def report():
    data = io.load(p.old.prev.src.DEST, PINS[7117])
    fixed = io.load(p.old.prev.DEST, PINS[7120])
    passed = io.load(p.old.prev.src.file(7122, "verify"), PINS[7122])["passed"]
    policy = io.load(p.DEST, PINS[7129])
    result = io.load(score.DEST, PINS[7130])
    return {
        "run": 7131,
        "registration": p.REG,
        "sources": [PINS[i] for i in (7117, 7120, 7122, 7126, 7129, 7130)],
        "layout": "Reconstruct the posterior and actions, permit at most one inspected input per eight tickets and compare all conditional and mixed results.",
    }, check(data, fixed, policy, result, passed, False)


if __name__ == "__main__":
    io.save(DEST, *report())
