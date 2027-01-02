"""R6707. Joint path resampling, stratified by population and focal source."""

import numpy as np
import rtm_repair_nextcheck_score as score

src = score.src
io = src.io
PINS = src.PINS
DEST = src.file(6707, "paths")
SEED = 670701
REPS = 10000
LABELS = (
    "qwenChanging",
    "gemmaChanging",
    "qwenStable",
    "gemmaStable",
    "changingBrier",
    "stableBrier",
    "onsetBrier",
    "repairBrier",
    "onsetLag",
    "repairLag",
)


def metrics(x):
    reward, brier, switch = x["reward"], x["brier"], x["switch"]
    if (
        reward.shape != (2, 8, 4, 2, 32)
        or brier.shape != (8, 4, 2, 32)
        or switch.shape != (8, 2, 2, 32, 4)
        or not all(np.isfinite(a).all() for a in (reward, brier, switch))
    ):
        raise ValueError("Bad path layout")
    r = reward.transpose(1, 0, 2, 3, 4)
    return np.concatenate(
        [
            r[:, :, 1:].mean(2),
            r[:, :, 0],
            brier[:, 1:].mean(1, keepdims=True),
            brier[:, :1],
            switch[..., 0],
            switch[..., 1],
        ],
        axis=1,
    )


def bootstrap(paths):
    rng = np.random.default_rng(SEED)
    weights = np.empty((REPS, 2, 32))
    for parity in (0, 1):
        weights[:, :, parity::2] = rng.multinomial(
            16, np.full(16, 1 / 16), size=(REPS, 2)
        )
    samples = weights.reshape(REPS, 64) @ paths.reshape(-1, 64).T / 64
    return np.quantile(samples, [0.025, 0.975], axis=0).reshape(2, *paths.shape[:2])


def report():
    chosen = io.load(src.file(6702, "select"), PINS[6702])["chosen"]
    np.testing.assert_array_equal(chosen, [2, 7])
    audit = io.load(src.file(6706, "verify"), PINS[6706])
    if audit["mismatch"].any() or (audit["count"].sum(-1) != 360).any():
        raise ValueError("Decision or budget mismatch")
    for k in ("forecastMax", "brierError", "rewardError"):
        np.testing.assert_allclose(audit[k], 0, atol=1e-12, rtol=0)
    x = io.load(score.DEST, PINS[6705])
    for k in ("gap", "count"):
        np.testing.assert_array_equal(audit[k], x[k])
    comparisons = np.array([chosen[0], 1, 0])
    raw = metrics(x)
    delta = raw[chosen[1]] - raw[comparisons]
    return {
        "run": 6707,
        "registration": src.REG,
        "selection": PINS[6702],
        "freeze": PINS[6704],
        "sources": [PINS[n] for n in (6702, 6704, 6705, 6706)],
        "rules": src.RULES,
        "metrics": LABELS,
        "seed": SEED,
        "replicates": REPS,
        "layout": "Level for all eight rules. Path, center and percentile interval for candidate minus each comparator, metrics, population and path. All reader, scenario and rule contrasts share weights. Random comparator diagnostic only.",
    }, {
        "comparisons": comparisons,
        "level": raw.mean((-2, -1)),
        "path": delta,
        "center": delta.mean((-2, -1)),
        "interval": bootstrap(delta),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
