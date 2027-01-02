"""R8071. Three fresh initializations, each paired across two fixed schedules."""

import numpy as np
import rtm_repair_memoquotabatch_data as base

io, PINS, ARMS, MODELS = base.io, base.PINS, base.ARMS, base.MODELS
SEEDS = (807101, 807102, 807103)
SEED = SEEDS
CAPTURE_LAYOUT = "First axes are initialization then random/grouped north schedule. Inner dimensions follow R8063. Initial parameter hashes are ASCII SHA-256 for internal and external before each schedule. Complete training and evaluation arrays retained."
REG = "de5a48bf37a3b9a66cc58d15c47bd28b90dfd67c"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoquotaseed-{label}.json"


DEST = file(8071, "data")


def public(d):
    a = base.public(d)
    np.testing.assert_array_equal(d["seeds"], SEEDS)
    return {**a, "randomSteps": d["randomSteps"].copy(), "seeds": d["seeds"].copy()}


def report():
    first = io.load(base.base.DEST, PINS[8056])
    second = io.load(base.DEST, PINS[8062])
    if first.keys() != second.keys():
        raise ValueError("Different paired inputs")
    for k in first.keys() - {"steps"}:
        np.testing.assert_array_equal(first[k], second[k], err_msg=k)
    from rtm_repair_memoquotabatch_schedule import regroup

    np.testing.assert_array_equal(regroup(first), second["steps"])
    return {
        "run": 8071,
        "registration": REG,
        "sources": [PINS[8056], PINS[8062]],
        "layout": "Reuse both north orders, holding examples, per-row mass, and southern observations fixed. Only initialization varies between seed pairs.",
    }, {
        **second,
        "randomSteps": first["steps"],
        "seeds": np.asarray(SEEDS, dtype=np.int64),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
