"""R6726. Uncertainty over entire service histories nested within libraries."""

import numpy as np
import rtm_repair_switchboard_data as src

io, PINS = src.io, src.PINS
DEST = src.file(6726, "paths")
SEED = 672601
REPS = 10000
COMPARISONS = (
    "passive",
    "balanced",
    "independent",
    "copy",
    "restricted",
    "stable",
    "replacement",
    "alias",
)


def masks(w):
    t = np.arange(96)
    on, off = w["onset"][..., None], w["end"][..., None]
    if (off <= on).any() or (off > 80).any():
        raise ValueError("Invalid change times")
    return (t >= on) & (t < off), (t >= off) & (t < off + 16)


def average(score, valid):
    if (
        score.shape[-4:-1] != valid.shape
        or valid.dtype.kind != "b"
        or not valid.any(-1).all()
    ):
        raise ValueError("Invalid score or phase")
    return (score.mean(-1) * valid).sum(-1) / valid.sum(-1)


def contrasts(level):
    if level.shape != (3, 4, 5, 6, 12) or not np.isfinite(level).all():
        raise ValueError("Missing reader or path")
    primary = level[:, :, 1:3].mean(2)
    joint = primary[2, 3]
    diff = [joint - primary[m, h] for m, h in ((0, 3), (1, 3), (2, 1), (2, 0), (2, 2))]
    protection = level[2, 3] - level[2, 1]
    return np.stack([*diff, *protection[[0, 3, 4]]])


def report():
    w = io.load(src.DEST, PINS[6721])
    z = io.load(src.file(6724, "score"), PINS[6724])
    audit = io.load(src.file(6725, "audit"), PINS[6725])
    np.testing.assert_array_equal(audit["paid"], 96)
    np.testing.assert_array_equal(audit["matches"], 192)
    middle, after = masks(w)
    level = average(z["exact"], middle)
    level[:, :, 0] = z["exact"][:, :, 0].mean((-2, -1))
    returned = average(z["exact"], after)
    diff = contrasts(level)
    weights = np.random.default_rng(SEED).multinomial(
        12, np.full(12, 1 / 12), size=(REPS, 6)
    )
    boot = weights.reshape(REPS, 72) @ diff.reshape(len(diff), 72).T / 72
    return {
        "run": 6726,
        "registration": src.REG,
        "freeze": PINS[6723],
        "sources": [PINS[k] for k in (6721, 6723, 6724, 6725)],
        "seed": SEED,
        "replicates": REPS,
        "comparisons": COMPARISONS,
        "layout": "Mean exact response match over both services, stable full stream, otherwise changed period. First 16 after restoration. Paired differences per library and path. First five average both swaps. Last three compare to the independent reader. Resample within library, preserving the same path across interventions and environments.",
    }, {
        "level": level,
        "after": returned,
        "path": diff,
        "center": diff.mean((1, 2)),
        "interval": np.quantile(boot, [0.025, 0.975], axis=0),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
