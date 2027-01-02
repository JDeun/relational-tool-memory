"""R6530. Enumerate latent and corrupted signs and actual recheck branches."""

import numpy as np
import rtm_repair_equivariant_value as run
from test_repair_recheck_reference import reference

score = run.score
io = run.io
PINS = run.PINS
DEST = score.data.file(6530, "enumerate")
HEADS = (*run.ARMS, score.policy.HEADS.index("routeHalf"))


def report():
    _, _, sign, c = score.inputs()
    x = io.load(run.check.DEST, PINS[6528])
    y = io.load(score.DEST, PINS[6520])
    z = io.load(run.DEST, PINS[6529])
    errors = np.empty((2, 3, 3, 2, 3, 2, 2))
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
    detected = np.zeros((2, 3, 3, 48, 2))
    for e, rate in enumerate(run.damage.ERROR):
        for i, flip in enumerate(run.damage.policy.FLIPS):
            damaged = np.take(x["inspect"][..., i], np.arange(4) ^ flip, axis=-1)
            detected[:, e] += (rate * 0.5) * damaged.mean((-1, -2))
    expect = x["cost"][:, None] * run.damage.ERROR[None, :, None, None, None] * 0.5
    np.testing.assert_allclose(detected, expect, atol=1e-12, rtol=0)
    return {
        "run": 6530,
        "registration": run.check.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6441, 6513, 6516, 6519, 6520, 6528, 6529)],
        "heads": HEADS,
        "layout": "Reference errors by model, damage, policy, seed, head, population, action and check rate. Accept columns: value over magnitude, value over combined, internal unique at 40% corruption and value recheck. Detection by model, error, rule, ticket, population.",
    }, {
        "detected": detected,
        "error": errors,
        "accept": np.array(
            [checks[:, 0].all(), checks[:, 1:].all(), z["unique"][:, 2, 0, :, 0].all()]
        ),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
