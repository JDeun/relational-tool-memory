"""R6244. Retain the original plan as invalid before interpreting any cost."""

import rtm_repair_timing_bellman as independent
import rtm_repair_timing_train as train

io = train.io
PINS = train.PINS
DEST = train.data.file(6244, "timing-diagnose")


def report():
    x = io.load(train.DEST, PINS[6240])
    v, s = independent.solve(x["p"], x["weight"], 12)
    diff = (x["savings"] > 1e-12) != (s > 1e-12)
    if not diff.any():
        raise AssertionError("Expected to reproduce the lost ticket bug")
    return {
        "run": 6244,
        "registration": train.REG,
        "sources": [PINS[6240]],
        "invalid": [6240, 6241, 6242, 6243],
        "layout": "Signed errors against independent Bellman recursion, original minus reference. Differences in the unconstrained decision grid do not estimate how often a reachable action changes.",
    }, {
        "values_error": x["values"] - v,
        "savings_error": x["savings"] - s,
        "different": diff,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
