"""R6191. Cost gates and a Bayes floor for the same twelve-check summary."""

import numpy as np
import rtm_repair_write_correction as correction

score = correction.score
prior = score.prior
io = score.io
PINS = score.PINS
plan = score.plan
DEST = plan.data.file(6191, "write-detail")


def lower(pre, weights, z):
    # Joint mass of the visible row, fault side and agreement count.
    # M is not passed to any live policy. Average over the hidden convention.
    fault = weights.sum(-1) / 3
    normal = z[pre + "0mass12"][:, :, 0]
    reverse = z[pre + "1mass12"][:, :, 0]
    y = (
        normal[:, :, None, :, None] * fault[:, None, :]
        + reverse[:, :, None, :, None] * fault[:, None, ::-1]
    ) / 2
    np.testing.assert_allclose(y.sum((-3, -2, -1)), 1)
    stop = y.min(-1)
    inspect = 0.14 * y.sum(-1)
    return (12 * 0.14 + 52 * np.minimum(stop, inspect).sum((-1, -2))) / 64


def gates(x, c, lowerBound):
    cost = x["primary"][..., -1]
    avg = cost.mean(1)
    mix = avg[..., 0]
    gain = cost[:, 1, :, :, 2] - cost[:, 1, :, :, 0]
    best = avg[..., [5, 7, 8, 9, 10]].min(-1)
    external = avg[..., 5]
    flags = np.stack(
        [
            cost[..., 0].max(1) <= 0.13 + 1e-12,
            mix - external <= 0.005 + 1e-12,
            gain >= 0.1 - 1e-12,
            c["sensitivity"][..., 0] >= 0.05 - 1e-12,
            c["controls"].all(-1),
        ],
        -1,
    )
    ok = flags.all(-1)
    if (x["common"][..., -1].mean(1) < lowerBound[..., None] - 1e-11).any():
        raise ValueError("Cost below matched-information optimum")
    return {
        "passed": ok,
        "flags": flags,
        "gap": mix - lowerBound,
        "gain": gain,
        "advantage": best - mix,
        "distinct": ok & (best - mix >= 0.005 - 1e-12),
        "room": external - lowerBound,
        "floor": lowerBound,
    }


def report():
    x, c, s, z = [
        io.load(m.DEST, PINS[n])
        for n, m in (
            (6189, score),
            (6190, correction),
            (6175, prior.source),
            (6181, prior),
        )
    ]
    floor = np.stack([lower(pre, s[pre + "_weight"], z) for pre in plan.COHORTS])
    return {
        "run": 6191,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6189, 6190, 6175, 6181)],
        "layout": "Cohort, seed, model. Gates: cost in both directions, external calibration gap, gain over frozen when reversed, response to correction, controls. Room bounds possible advantage over external correction of this same reader when only its k is retained.",
    }, gates(x, c, floor)


if __name__ == "__main__":
    io.save(DEST, *report())
