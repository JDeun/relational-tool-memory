"""R7620. Choose the history with more leverage on the query before checking it."""

import numpy as np
import rtm_repair_memoprobe_policy as old
from rtm_repair_memoselect_policy import choose

io, PINS, src = old.io, old.PINS, old.src
REG = "5fe77ee57bf60af2994634f784d0d97265b157fc"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memosingle-{label}.json"


DEST = file(7620, "policy")


def select(margin):
    if margin.shape != (32, 2, 8) or not np.isfinite(margin).all():
        raise ValueError("Expected position scores")
    return 1 + choose(abs(margin[:, 0, :, None]) - abs(margin[:, 1, None, :]))


def policy(x):
    use = select(x["margin"])
    repeated = old.rerun()
    np.testing.assert_array_equal(repeated, x["repeat"])
    bank = old.same_outputs(repeated, x["actions"], x["full"], use)
    np.testing.assert_array_equal(bank, x["bank"])
    return {"useful": use, "weights": np.array([1.0, 0.5])}


def report():
    return {
        "run": 7620,
        "registration": REG,
        "sources": [PINS[7614]],
        "layout": "Twice the probability of verifying the first record, indexed by pair and both observed slots. The score uses the immutable R7614 actions and actual verified values.",
    }, policy(io.load(old.DEST, PINS[7614]))


if __name__ == "__main__":
    io.save(DEST, *report())
