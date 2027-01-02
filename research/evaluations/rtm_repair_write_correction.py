"""R6190. Count corrections, decision stability, live checks and ordinary interference."""

import numpy as np
import rtm_repair_write_score as score

actions = score.actions
plan = score.plan
prior = score.prior
io = score.io
PINS = score.PINS
DEST = plan.data.file(6190, "write-correction")


def control(z, m):
    flags = []
    stats = []
    for j, info in enumerate(m["details"]):
        row = []
        measurements = []
        for pre, n in zip(plan.COHORTS, (384, 3072), strict=True):
            y = info[pre]
            h = z[pre + "_states"][j]
            row.append(
                [
                    y["restored"] == 13 * n and np.array_equal(h[0], h[2]),
                    y["live"][0] == 18 and y["live"][1] <= 0.001,
                    y["ratio"] <= 0.20001 and y["baselineGap"] <= 0.001,
                    not z["general_flipCount"][j, :, 1].any()
                    and z["general_maxLogit"][j, :, 1].max() <= 0.001,
                ]
            )
            measurements.append(
                [y["ratio"], y["baselineGap"], y["live"][1], y["seconds"]]
            )
        flags.append(row)
        stats.append(measurements)
    general = np.stack(
        [
            z["general_" + key]
            for key in ("count", "flipCount", "lostCount", "gainedCount")
        ],
        -2,
    )
    return np.array(flags), np.array(stats), general


def sensitivity(x, pre, s, z):
    damage = x[pre + "_delta"]
    original = x[pre + "_score"]
    change = np.abs(damage) > 0.001
    flips = (
        actions.decide(actions.probability(original + damage))
        != x[pre + "_action"][:, :, 0]
    )
    # The direction prior is balanced. Fault reversal preserves visible row mass.
    row = s[pre + "_weight"].sum((1, 2)) / 3
    counts = sum(z[pre + str(rev) + "mass12"][:, :, 0] for rev in (0, 1)) / 2
    weights = counts[:, :, None, :] * row[None, None, :, None]
    np.testing.assert_allclose(weights.sum((-2, -1)), 1)
    return np.stack(
        [
            change.mean((-2, -1)),
            (change * weights).sum((-2, -1)),
            flips.mean((-2, -1)),
            (weights * flips).sum((-2, -1)),
            np.abs(damage).max((-2, -1)),
        ],
        -1,
    )


def report():
    x, s, z = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6188, actions), (6175, prior.source), (6181, prior))
    ]
    rows = [control(*actions.run(i)) for i in range(2)]
    ok, stats, ordinary = [np.stack(t, 1) for t in zip(*rows, strict=True)]
    return {
        "run": 6190,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6186, 6187, 6188, 6175, 6181)],
        "layout": "Cohort, seed, model. Sensitivity: |margin delta| > .001 and action changes, each uniform then weighted, max absolute change. Controls: exact restoration, live, norm and frozen, ordinary. Stats: ratio, frozen gap, live gap, replay seconds including two audit forwards. General seed, model, forced k in (0,6,12), count/changed/lost/gained, base/off/forced.",
    }, {
        "sensitivity": np.stack([sensitivity(x, pre, s, z) for pre in plan.COHORTS]),
        "controls": ok.transpose(2, 0, 1, 3),
        "stats": stats.transpose(2, 0, 1, 3),
        "general": ordinary,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
