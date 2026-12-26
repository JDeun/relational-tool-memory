"""R8253. Rebuild posterior decisions and integrate both reported bits independently."""

import numpy as np
import rtm_repair_memobranchrisk_policy as p
from rtm_repair_memobranchrisk_audit import audit
from rtm_repair_memobranchrisk_check import check

io, PINS = p.io, p.PINS
DEST = p.file(8253, "verify")


def report():
    h = io.load(p.DEST, PINS[8251])
    ref = io.load(p.previous.DEST, PINS[8248])
    raw = io.load(p.previous.p.file(8242, "policy"), PINS[8242])
    a = io.load(p.previous.p.previous.file(8234, "score"), PINS[8234])
    z = io.load(p.file(8252, "score"), PINS[8252])
    old = io.load(p.previous.file(8249, "score"), PINS[8249])
    audit(raw["scores"], raw["states"], raw["choice"], ref["table"], h)
    checked = check(
        h,
        ref["table"],
        a["reply"],
        a["target"],
        a["keep"],
        a["group"],
        ref["weights"],
        z,
    )
    np.testing.assert_allclose(
        z["rate"][..., 27:33], old["rate"][..., 0], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        z["rate"][..., 33:], old["rate"][..., 2:].reshape(2, 2, -1), atol=1e-12, rtol=0
    )
    return {
        "run": 8253,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8234, 8242, 8248, 8249, 8251, 8252)],
        "layout": "Independent verification of branch ranking, modal rule, error integration, paired intervals and R8249 controls.",
    }, checked


if __name__ == "__main__":
    io.save(DEST, *report())
