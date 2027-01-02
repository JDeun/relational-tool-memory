"""R6512. Check internal and direct choices with explicit corruption branches."""

import numpy as np
import rtm_repair_allocation_uncertainty as audit
from test_repair_recheck_reference import reference

run = audit.run
p = run.p
io = p.io
PINS = p.PINS
DEST = p.file(6512, "verify")
HEADS = (0, 30)


def report():
    k, u, sign, c = run.prev.core.inputs()
    x = io.load(p.DEST, PINS[6509])
    y = io.load(run.DEST, PINS[6510])
    z = io.load(audit.DEST, PINS[6511])
    error = np.empty((2, 4, 2, 2, 2, 4))
    for m, r, s, h in np.ndindex(2, 4, 2, 2):
        head = HEADS[h]
        ref = reference(
            sign[m, s, head],
            k["off"][m],
            k["gate"][m, 0],
            u["topic"],
            c,
            x["inspect"][m, r],
            0.4,
        )
        error[m, r, s, h] = abs(ref - y["values"][m, 2, r, s, head])
    np.testing.assert_allclose(error, 0, atol=1e-12, rtol=0)
    n = z["jack"].shape[-1]
    center = z["jack"].mean(-1, keepdims=True)
    se = np.sqrt((n - 1) / n * ((z["jack"] - center) ** 2).sum(-1))
    np.testing.assert_allclose(se, z["se"], atol=1e-12, rtol=0)
    return {
        "run": 6512,
        "registration": p.REG,
        "sources": [
            PINS[i] for i in (6441, 6462, 6466, 6469, 6470, 6498, 6509, 6510, 6511)
        ],
        "heads": HEADS,
        "layout": "Reference errors by model, policy, seed, head, population and metric. Accept: combined over both constituent controls including preservation, combined internal unique gain under 40 percent damage.",
    }, {
        "error": error,
        "accept": np.array([y["criteria"][:, 1:].all(), y["unique"][:, 2, 2].all()]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
