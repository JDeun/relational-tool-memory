"""R6544. Paired trajectory resampling, stratified by initial reversal side."""

import numpy as np
import rtm_repair_drift_score as score

io = score.io
PINS = score.PINS
policy = score.policy
DEST = score.data.file(6544, "uncertainty")
SEED = 654401
REPS = 10000
NAMES = (*score.CONTRASTS, "routeHalf", "bestExternal", "bestFixed")


def differences(means):
    # Means over paths for each model, seed, rule, head and scenario.
    x = means[:, :, :, 0, 0]
    fixed = means[:, :, :, 0]
    delta = x[:, :, :, None] - np.concatenate(
        [
            means[:, :, :, 1:, 0],
            fixed[:, :, :, score.ROUTE : score.ROUTE + 1],
            fixed[:, :, :, policy.EXT].max(3, keepdims=True),
            fixed[:, :, :, policy.MATCH].max(3, keepdims=True),
        ],
        axis=3,
    )
    return delta.mean(2)


def bootstrap(path):
    n = path.shape[-1]
    if n != 16 or path.shape[-2] != 2:
        raise ValueError("Expected two groups of sixteen paired paths")
    rng = np.random.default_rng(SEED)
    reps = []
    for _ in range(REPS // 100):
        w = np.zeros((100, 2, n))
        for parity in (0, 1):
            w[:, :, parity::2] = rng.multinomial(
                n // 2, np.full(n // 2, 2 / n), size=(100, 2)
            )
        # Use the same multiplicities for the two seeds, readers and conditions.
        means = (w.reshape(100, -1) @ path.reshape(-1, n * 2).T / (2 * n)).reshape(
            100, *path.shape[:-2]
        )
        reps.append(differences(means))
    center = differences(path.mean((-1, -2))[None])[0]
    sample = np.concatenate(reps)
    return (
        center,
        np.quantile(sample, [0.025, 0.975], axis=0),
        sample.std(axis=0, ddof=1),
    )


def report():
    y = io.load(score.DEST, PINS[6540])
    center, interval, se = bootstrap(y["path"])
    np.testing.assert_allclose(
        center[:, :4], y["diff"].mean((1, -1)), rtol=0, atol=1e-12
    )
    return {
        "run": 6544,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[6540]],
        "seed": SEED,
        "reps": REPS,
        "comparators": NAMES,
        "layout": "Differences by model, comparator and scenario. Fixed texts. Independent draws by population and initial reversal side, paired on whole 720-request paths. Average populations and reselect best comparator per model and seed before averaging seeds. Descriptive percentile intervals without multiplicity correction.",
    }, {"center": center, "interval": interval, "se": se}


if __name__ == "__main__":
    io.save(DEST, *report())
