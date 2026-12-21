"""R6602. Paired path uncertainty, including the all-arm controls."""

import numpy as np
import rtm_repair_drift_uncertainty as old
import rtm_repair_replica_score as score

io = score.io
PINS = score.PINS
policy = score.policy
DEST = score.data.file(6602, "uncertainty")
NAMES = (
    *policy.ARMS[:-1],
    "routeHalf",
    "bestExternal",
    "bestFixed",
    "allExternal",
    "allFixed",
)


def bootstrap(path):
    # Shared path weights across arms, readers, scenarios and seeds.
    n = path.shape[-1]
    if n != 16 or path.shape[-2] != 2:
        raise ValueError("Path count")
    rng = np.random.default_rng(old.SEED)

    def gaps(means):
        within = old.differences(means[:, :, :, [2, 0, 1]])
        main = means[:, :, :, 2, 0]
        global_gap = np.stack(
            [
                main - means[:, :, :, :, k].max((3, 4))
                for k in (policy.EXT, policy.MATCH)
            ],
            3,
        )
        return np.concatenate([within, global_gap.mean(2)], 2)

    reps = []
    for _ in range(old.REPS // 100):
        w = np.zeros((100, 2, n))
        for i in range(2):
            w[:, :, i::2] = rng.multinomial(
                n // 2, np.full(n // 2, 2 / n), size=(100, 2)
            )
        means = (w.reshape(100, -1) @ path.reshape(-1, 2 * n).T / (2 * n)).reshape(
            100, *path.shape[:-2]
        )
        reps.append(gaps(means))
    sample = np.concatenate(reps)
    return (
        gaps(path.mean((-1, -2))[None])[0],
        np.quantile(sample, [0.025, 0.975], axis=0),
        sample.std(axis=0, ddof=1),
    )


def report():
    y = io.load(score.DEST, PINS[6596])
    center, interval, se = bootstrap(y["path"])
    np.testing.assert_allclose(
        center[:, 0, :5], y["delta"].mean((1, -1)), atol=1e-12, rtol=0
    )
    return {
        "run": 6602,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[6596]],
        "seed": old.SEED,
        "reps": old.REPS,
        "comparators": NAMES,
        "layout": "ProductSoft minus each comparator, by model and scenario. Reported separately per scenario. Average groups then reselect the best controls for each model and seed before averaging seeds. Paired path bootstrap by group and starting side. Descriptive pointwise intervals conditional on tickets, training seeds, tools and simulator.",
    }, {"center": center, "interval": interval, "se": se}


if __name__ == "__main__":
    io.save(DEST, *report())
