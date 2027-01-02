"""R6502. Independent score and budget reconstruction on frozen requests."""

import numpy as np
import rtm_repair_directive_audit as audit
import rtm_repair_directive_budget as budget
import rtm_repair_directive_outcome as v
from test_repair_directive_cost import verify_cost
from test_repair_intent_reference import reference

p = budget.p
io = p.io
PINS = p.PINS
DEST = p.data.file(6502, "verify")


def report():
    k, u, sign, c = v.inputs()
    w = io.load(v.DEST, PINS[6499])
    b = io.load(budget.DEST, PINS[6500])
    a = io.load(audit.DEST, PINS[6501])
    z = io.load(p.DEST, PINS[6497])
    arrays = budget.ordered(z, k)
    error = np.empty((2, 2, sign.shape[2], 2, 4))
    cost = []
    for j in range(2):
        cost.append(verify_cost(*(x[j] for x in arrays), b["expected"][j, :3]))
        for seed, rows in enumerate(sign[j]):
            for h, choice in enumerate(rows):
                check = reference(choice, k["off"][j], k["gate"][j, 0], u["topic"], c)
                error[j, seed, h] = abs(check - w["values"][j, 0, seed, h])
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(a["enabled"][:, 0].sum(-1), k["general"][:, 0])
    checks = np.stack(
        [
            k["sep"],
            k["matched"],
            b["check"].all(1),
            k["pass"][:, 0],
            w["useful"][:, 0].all((-1, -2)),
            w["unique"][:, 0].all((-1, -2)),
        ],
        -1,
    )
    return {
        "run": 6502,
        "registration": p.data.REG,
        "freeze": v.score.FREEZE,
        "sources": [
            PINS[n]
            for n in (6441, 6462, 6466, 6469, 6470, 6497, 6498, 6499, 6500, 6501)
        ],
        "layout": "Primary score errors for every reader, and budget reconstruction errors. Checks per model: separation, matched first, selective review, intent, action plus preservation, unique.",
    }, {
        "error": error,
        "cost": np.array(cost),
        "checks": checks,
        "accept": checks.all(0),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
