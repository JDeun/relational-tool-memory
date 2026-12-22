"""R8238. Independently read each rule and resample the paired outcomes."""

import numpy as np
import rtm_repair_memoruleview_policy as p
from rtm_repair_memoruleview_check import check
from rtm_repair_memoruleview_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8238, "verify")


def report():
    original = io.load(p.p.file(8233, "policy"), PINS[8233])
    z = io.load(p.p.file(8234, "score"), PINS[8234])
    h = io.load(p.DEST, PINS[8236])
    score = io.load(p.file(8237, "score"), PINS[8237])
    m = replay(original["scores"], original["states"])
    np.testing.assert_allclose(h["margins"], m, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(h["actions"], m > 0)
    act = np.empty((2, 128, 8, 45), bool)
    for j, i in np.ndindex(2, 128):
        y = z["reply"][j, i]
        act[j, i, :, :12] = m[j, i, y] > 0
        act[j, i, :, 12:] = original["actions"][j, i, y]
    np.testing.assert_array_equal(z["counts"][:, :33], score["counts"][:, 12:])
    return {
        "run": 8238,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8233, 8234, 8236, 8237)],
        "layout": "Hard and soft predictions reconstructed from the signed truth table independently.",
    }, check(act, z["target"], z["keep"], z["group"], score)


if __name__ == "__main__":
    io.save(DEST, *report())
