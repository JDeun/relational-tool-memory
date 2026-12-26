"""R8229. Verify expected action routing by explicit audit-sequence enumeration."""

import numpy as np
import rtm_repair_memofreshaudit_policy as p
from rtm_repair_memofreshaudit_check import check
from rtm_repair_memofreshaudit_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8229, "verify")


def report():
    original = io.load(p.source.DEST, PINS[8221])
    h = io.load(p.DEST, PINS[8227])
    z = io.load(p.source.p.file(8219, "score"), PINS[8219])
    score = io.load(p.file(8228, "score"), PINS[8228])
    np.testing.assert_array_equal(h["table"], original["table"])
    w = replay()
    np.testing.assert_allclose(w, h["weights"], rtol=0, atol=1e-12)
    return {
        "run": 8229,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8219, 8221, 8227, 8228)],
        "layout": "Integrate all binary audit sequences and latent transitions independently, reconstruct the rate, interval and policy gates.",
    }, check(
        h["weights"],
        original["table"],
        z["reply"],
        z["target"],
        z["keep"],
        z["group"],
        score,
    )


if __name__ == "__main__":
    io.save(DEST, *report())
