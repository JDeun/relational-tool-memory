"""R6733. Compare recoveries at fixed probes with path-paired intervals."""

import numpy as np
import rtm_repair_fanout_data as src
import rtm_repair_switchboard_paths as old

io, PINS = src.io, src.PINS
DEST = src.file(6733, "paths")
SEED = 673301
REPS = 10000
LABELS = (
    "swapVsPermutation",
    "shareVsPermutation",
    "swapVsRestricted",
    "shareVsIndependent",
    "stableVsIndependent",
    "unrelatedVsIndependent",
    "structuredVsUniform",
)


def contrasts(a):
    if a.shape != (2, 6, 5, 6, 12) or not np.isfinite(a).all():
        raise ValueError("Invalid series")
    diff = a[0, 5] - a[0]
    primary = np.stack(
        [
            diff[3, 1:3].mean(0),
            diff[3, 4],
            diff[2, 1:3].mean(0),
            diff[1, 4],
            diff[1, 0],
            diff[1, 3],
            diff[4, [1, 2, 4]].mean(0),
        ]
    )
    stress = a[1, 5, 1:] - a[1, [4, 1], 1:]
    return primary, stress


def report():
    w = io.load(src.DEST, PINS[6729])
    z = io.load(src.file(6731, "score"), PINS[6731])
    check = io.load(src.file(6732, "verify"), PINS[6732])
    np.testing.assert_array_equal(check["mismatch"], 0)
    np.testing.assert_array_equal(check["paid"], 96)
    level = []
    for j in (0, 1):
        active, _ = old.masks(src.unpack(w, j))
        values = old.average(z["exact"][j], active)
        values[:, 0] = z["exact"][j, :, 0].mean((-2, -1))
        level.append(values)
    level = np.stack(level)
    primary, stress = contrasts(level)
    rng = np.random.default_rng(SEED)

    def band(x):
        weights = rng.multinomial(12, np.full(12, 1 / 12), size=(REPS, 6))
        samples = weights.reshape(REPS, 72) @ x.reshape(-1, 72).T / 72
        return np.quantile(samples, [0.025, 0.975], axis=0).reshape((2, *x.shape[:-2]))

    return {
        "run": 6733,
        "registration": src.REG,
        "freeze": PINS[6730],
        "seed": SEED,
        "replicates": REPS,
        "sources": [PINS[n] for n in (6729, 6730, 6731, 6732)],
        "primary": LABELS,
        "layout": "Per-path exact recovery for the original and stress panels. First panel has seven contrasts. Stress compares to uniform then independent on each changed condition. Separate paired path samples per panel, stratified by library.",
    }, {
        "level": level,
        "primary": primary,
        "stress": stress,
        "interval": band(primary),
        "stressBand": band(stress),
        "corrected": (z["fixed"].astype(int) - z["bad"].astype(int)).sum((-1, -2)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
