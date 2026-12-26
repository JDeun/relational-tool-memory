"""R7942. Freeze per-tool utilities for the three available profile actions."""

import numpy as np
import rtm_repair_memopersist_data as src
from rtm_repair_memoreviseorder_policy import RATES

io, PINS = src.io, src.PINS
REG = "200edb96ac3f9bd91b0210d97daf3e35bf9e8235"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopersistlimit-{label}.json"


DEST = file(7942, "policy")


def policy(z):
    v = z["vote"]
    if v.shape != (2, 3, 64, 2, 2, 2, 9) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Unexpected votes")
    np.testing.assert_array_equal(z["rates"], RATES)
    e, f = RATES.T
    avg = v.mean(3)
    out = np.zeros((2, 64, 5, 9, 3))
    for t, h, j in np.ndindex(2, 2, 2):
        mass = (e if h != t else 1 - e) * (f if j != t else 1 - f) / 2
        score = (1 + (1 - 2 * t) * avg[:, :, :, h, j, :]) / 2
        out += np.einsum("mptr,s->mtsrp", score, mass)
    return {"accuracy": out, "rates": RATES}


def report():
    return {
        "run": 7942,
        "registration": REG,
        "sources": [PINS[7933]],
        "layout": "Per-model, tool, true rate pair, reader and input profile utility. Averaged over timing, truth, and errors before optimization. Ex post diagnostic only.",
    }, policy(io.load(src.file(7933, "policy"), PINS[7933]))


if __name__ == "__main__":
    io.save(DEST, *report())
