"""R6456. Rebuild signed rewards from both directions and library outputs."""

import numpy as np
import rtm_repair_ordered_score as score
from test_repair_ordered_reference import reference

PINS = score.PINS
io = score.io
DEST = score.data.file(6456, "verify")


def report():
    a, z, choices, c = score.inputs()
    source = score.sample.source
    old = io.load(source.previous.score.prior.DEST, PINS[6402])
    raw = io.load(source.DEST, PINS[6441])
    mass = raw["cases"][np.arange(2)[:, None, None, None], z["eval"]]
    means = 2 * mass[..., 0] / mass.sum(-1) - 1
    np.testing.assert_allclose(means, c, rtol=0, atol=1e-12)
    y = io.load(score.DEST, PINS[6452])
    t = np.zeros(48, int)
    t[y["pairs"][:, 1]] = 1
    np.testing.assert_array_equal(t, y["topic"])
    alternate = reference(choices, t, a["family"], old["point"], means)
    error = abs(y["rate"] - alternate)
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    ok = io.load(score.data.file(6455, "restore"), PINS[6455])
    if (ok["check"][..., 0] != 24).any():
        raise ValueError("Insufficient full runs")
    return {
        "run": 6456,
        "registration": score.data.REG,
        "sources": [PINS[n] for n in (6402, 6441, 6445, 6448, 6451, 6452, 6455)],
        "layout": "Absolute difference from explicit choice outcomes using the library reward table. Acceptance is the prespecified unique gain gate after all replay checks.",
    }, {"error": error, "accept": y["adopt"]}


if __name__ == "__main__":
    io.save(DEST, *report())
