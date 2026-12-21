"""R6526. Enumerate latent and corrupted signs and actual recheck branches."""

import numpy as np
import rtm_repair_equivariant_damage as run
from test_repair_recheck_reference import reference

score = run.score
io = run.io
PINS = run.PINS
DEST = score.data.file(6526, "replay")
HEADS = (*run.ARMS, score.policy.HEADS.index("routeHalf"))


def report():
    _, _, sign, c = score.inputs()
    x = io.load(run.check.DEST, PINS[6524])
    y = io.load(score.DEST, PINS[6520])
    z = io.load(run.DEST, PINS[6525])
    errors = np.empty((2, 3, 4, 2, 3, 2, 2))
    for m, e, r, s, h in np.ndindex(errors.shape[:-2]):
        head = HEADS[h]
        ref = reference(
            sign[m, s, head],
            run.UNUSED,
            run.ACTIVE,
            y["topic"],
            c,
            x["inspect"][m, r],
            run.damage.ERROR[e],
        )
        errors[m, e, r, s, h] = abs(ref[:, [0, 2]] - z["values"][m, e, r, s, head])
    np.testing.assert_allclose(errors, 0, atol=1e-12, rtol=0)
    diffs = z["values"][:, 2, ..., 0]
    measured = np.stack([diffs[:, :, :, head] for head in HEADS[:2]], -2)
    checks = np.stack(
        [measured[:, a] >= measured[:, b] + 0.001 - 1e-12 for a, b in run.COMPS], 1
    )
    np.testing.assert_array_equal(checks, z["tests"])
    return {
        "run": 6526,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6441, 6513, 6516, 6519, 6520, 6524, 6525)],
        "heads": HEADS,
        "layout": "Reference errors by model, damage, policy, seed, head, population, action and check rate. Accept columns: impact over constant, combined over both controls, joint internal over alternatives at 40% corruption and combined recheck.",
    }, {
        "error": errors,
        "accept": np.array(
            [checks[:, 0].all(), checks[:, 1:].all(), z["unique"][:, 2, 2, :, 0].all()]
        ),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
