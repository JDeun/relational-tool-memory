"""R8226. Replay each parameter vector and verify the paired ablations."""

import numpy as np
import rtm_repair_memotutor_policy as p
from rtm_repair_memotutor_check import check
from rtm_repair_memotutor_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8226, "verify")


def report():
    d = io.load(p.p.DEST, PINS[8215])
    c = io.load(p.p.file(8218, "policy"), PINS[8218])
    z = io.load(p.p.file(8219, "score"), PINS[8219])
    h = io.load(p.DEST, PINS[8224])
    score = io.load(p.file(8225, "score"), PINS[8225])
    comp = np.empty((2, 128, 8, 25), bool)
    for j, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(j + 8216, name), PINS[j + 8216])
        independent = replay(d, x, h["params"][j])
        for k in ("pick", "label"):
            np.testing.assert_array_equal(independent[k], h[k][j])
        np.testing.assert_allclose(
            independent["logits"], h["logits"][j], rtol=0, atol=1e-10
        )
        np.testing.assert_array_equal(independent["logits"] > 0, h["logits"][j] > 0)
        np.testing.assert_array_equal(
            h["params"][j, :, :, :2], h["trace"][j, :, :, -1, 2:]
        )
        for i, y in enumerate(z["reply"][j]):
            comp[j, i] = c["actions"][j, i, y][:, [0, *range(9, 33)]]
    return {
        "run": 8226,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8215, 8216, 8217, 8218, 8219, 8224, 8225)],
        "layout": "Independently reconstructed hidden candidate values, decisions, training labels, and family-level comparisons.",
    }, check(h["logits"], z["reply"], z["target"], z["keep"], z["group"], comp, score)


if __name__ == "__main__":
    io.save(DEST, *report())
