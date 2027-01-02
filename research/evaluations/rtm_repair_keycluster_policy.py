"""R7405. Pair comparisons and collapse repeated displays within each item."""

import numpy as np
import rtm_repair_keycopy_policy as base

io, PINS, src = base.io, base.PINS, base.src
REG = "e5a90ae9a2c6d5e164c078eea850b7b2cde165c4"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-keycluster-{label}.json"


DEST = file(7405, "policy")


def design(route):
    if route.shape != (320, 5) or not np.array_equal(
        route[:, :4], np.array(list(np.ndindex(40, 2, 2, 2)))
    ):
        raise ValueError("Unexpected event order")
    events = np.arange(32, 160).reshape(32, 4)
    control = np.array([0, 5, 1, 2])
    return {
        "events": events,
        "control": control,
        "threshold": np.array([0.05, 0.05, 0.01, 0.01]),
        "alpha": np.array(0.05),
    }


def report():
    d = io.load(src.DEST, PINS[7399])
    f = io.load(base.DEST, PINS[7402])
    return {
        "run": 7405,
        "registration": REG,
        "sources": [PINS[7399], PINS[7402]],
        "layout": "One cluster per evaluation item. Four references per model, all eight tests in one Holm family.",
    }, {**design(d["route"]), "votes": f["votes"], "passed": f["passed"]}


if __name__ == "__main__":
    io.save(DEST, *report())
