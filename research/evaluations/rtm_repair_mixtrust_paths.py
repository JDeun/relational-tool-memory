"""R6771. Paired path bootstrap for the two independent trust panels."""

import numpy as np
import rtm_repair_mixtrust_tune as src

io, PINS = src.io, src.PINS
DEST = src.file(6771, "paths")
SEED = 676606
REPS = 10_000
PANELS = ("original", "permuted")
READERS = ("adaptive", "fixed", "structured257", "factorized", "half")
LABELS = (
    "primary",
    "stable",
    "swapOrPermutation",
    "allUnrelated",
    "oneUnrelated",
    "overlap",
)
DENOM = np.array([384, *([192] * 5)])


def summarize(exact):
    """Aggregate both services over all 96 steps, pairing paths within libraries."""
    exact = np.asarray(exact)
    if exact.shape != (2, 5, 5, 6, 12, 96, 2) or exact.dtype.kind != "b":
        raise ValueError("Expected binary service matches for both registered panels")
    counts = exact.sum(axis=(-1, -2))
    primary = counts[:, :, 1:2] + counts[:, :, 4:5]
    total = np.concatenate([primary, counts], axis=2)
    paired = total[:, :1] - total[:, 1:]
    rng = np.random.default_rng(SEED)
    intervals = []
    for panel in paired:
        # Every replicate keeps each library and reuses a path's multiplicity
        # across all readers, scenarios and the joint primary endpoint.
        weight = rng.multinomial(12, np.full(12, 1 / 12), size=(REPS, 6))
        draws = weight.reshape(REPS, 72) @ panel.reshape(-1, 72).T
        quantiles = np.quantile(draws, [0.025, 0.975], axis=0)
        intervals.append(quantiles.reshape(2, *panel.shape[:2]))
    return {
        "level": total / DENOM[:, None, None],
        "rate": total.sum((-1, -2)) / (72 * DENOM),
        "path": paired / DENOM[:, None, None],
        "center": paired.sum((-1, -2)) / (72 * DENOM),
        "interval": np.stack(intervals, axis=1) / (72 * DENOM),
    }


def report():
    io.load(src.file(6770, "verify"), PINS[6770])
    score = io.load(src.file(6769, "score"), PINS[6769])
    return {
        "run": 6771,
        "registration": src.REG,
        "freeze": PINS[6768],
        "sources": [PINS[n] for n in (6768, 6769, 6770)],
        "seed": SEED,
        "replicates": REPS,
        "panels": PANELS,
        "readers": READERS,
        "comparisons": READERS[1:],
        "endpoints": LABELS,
        "layout": (
            "Level by panel, reader, endpoint, library and path. Rate averages all 72 paths. "
            "Path and center give adaptive minus each comparison. Interval prepends the "
            "lower and upper percentile axis to center. Primary averages swap or permutation "
            "and overlap across all 96 steps and both services. Each panel is resampled "
            "independently within its six libraries."
        ),
    }, summarize(score["exact"])


if __name__ == "__main__":
    io.save(DEST, *report())
