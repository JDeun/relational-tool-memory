"""R6403. Reconstruct the transferred inspection results one hidden rule at a time."""

import numpy as np
import rtm_repair_focus_score as score
from rtm_repair_cause_check import reweight
from test_repair_focus_reference import verify

io = score.io
PINS = score.PINS
DEST = score.data.file(6403, "verify")


def report():
    c, z, b, v, _, p, _ = score.inputs()
    u = io.load(score.DEST, PINS[6402])
    topic = np.zeros(48, int)
    topic[u["pairs"][:, 1]] = 1
    np.testing.assert_array_equal(topic, u["topic"])
    np.testing.assert_allclose(
        u["point"],
        np.broadcast_to([[0.8275, 0.4], [0.4, 0.8275]], (6, 2, 2)),
        rtol=0,
        atol=1e-14,
    )
    estimates = np.stack(
        [
            verify(
                c,
                z,
                b,
                v,
                reweight(c, z, e / 20, r / 10),
                p["choice"],
                topic,
                p["head"],
                p["part"],
            )
            for e, r in u["grid"]
        ],
        axis=3,
    )
    error = abs(estimates - u["rate"])
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(estimates[:, :, 5], 0.61375, rtol=0, atol=1e-12)
    return {
        "run": 6403,
        "registration": score.data.REG,
        "sources": [PINS[n] for n in (6376, 6378, 6380, 6383, 6400, 6402)],
        "layout": "Absolute differences after independent likelihood and per-rule response aggregation.",
    }, {"error": error}


if __name__ == "__main__":
    io.save(DEST, *report())
