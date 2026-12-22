"""R8139. Recompute conditional probabilities independently on the fresh draw."""

from math import exp, fsum, log, sqrt

import numpy as np
import rtm_repair_memooriginrepeat_policy as p
from rtm_repair_memooriginbound_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8139, "verify")


def audit(h, z):
    if h["counts"].shape != (p.N, 8, 4) or not (h["counts"].sum(2) == 4).all():
        raise ValueError("Calibration budget mismatch")
    belief, loss = replay(h["counts"])
    np.testing.assert_allclose(h["belief"], belief, atol=1e-12, rtol=0)
    x = (loss[:, 0] + loss[:, 1]) / 2
    center = fsum(x) / p.N
    band = center + np.array([-1, 1]) * sqrt(2 * log(200) / p.N) / exp(1)
    for k, a in {"estimate": center, "values": x, "band": band}.items():
        np.testing.assert_allclose(z[k], a, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(z["lowerExceeds"], band[0] > 0.01)
    return {
        "estimate": np.array(center),
        "band": band,
        "lowerExceeds": np.array(band[0] > 0.01),
    }


def report():
    h = io.load(p.DEST, PINS[8137])
    z = io.load(p.file(8138, "score"), PINS[8138])
    return {
        "run": 8139,
        "registration": p.REG,
        "sources": [PINS[8137], PINS[8138]],
        "layout": "Direct likelihood replay on the independent groups, without combining any earlier estimates.",
    }, audit(h, z)


if __name__ == "__main__":
    io.save(DEST, *report())
