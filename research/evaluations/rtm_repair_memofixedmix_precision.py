"""How much of the difference between write and logit blends is well resolved?"""

import numpy as np
from rtm_repair_memofixedmix_integrate import integrate
from rtm_repair_memofixedmix_policy import DEST, PINS, io, sign

LEVELS = (0.0, 1e-5, 1e-4, 0.003)


def intervals(m, eps):
    if eps < 0 or not np.isfinite(eps) or not np.isfinite(m).all() or m.shape[-1] != 2:
        raise ValueError("Expected a finite pair and nonnegative tolerance")
    # The mean of two presentation-aligned logit differences has L1 norm 2.
    # Convex weighting over the two records cannot enlarge this bound.
    lo = sign(m - 2 * eps)
    hi = sign(m + 2 * eps)
    forced = (lo[..., 0] > hi[..., 1]) | (lo[..., 1] > hi[..., 0])
    possible = ~(
        (lo[..., 0] == hi[..., 1])
        & (lo[..., 1] == hi[..., 0])
        & (lo[..., 0] == lo[..., 1])
    )
    # The first (constant) reference makes integrate return probabilities
    # of each event directly via its disagreement statistic.
    return np.stack((np.zeros_like(forced), forced, possible), -1).astype(np.int8)


def bounds(x):
    rows = []
    for eps in LEVELS:
        limits = [intervals(x[k + "Margin"][..., :2], eps) for k in ("base", "flip")]
        # Unchanged versions use the same readout. For a version flip
        # with identical returns keep the conservative outer bound.
        limits[0].fill(0)
        result = integrate(*limits)["changed"].mean((1, 2))[:, 1:]
        rows.append(result)
    return np.stack(rows)


if __name__ == "__main__":
    x = io.load(DEST, PINS[7996])
    for eps, values in zip(LEVELS, bounds(x), strict=True):
        print(eps, values.tolist())
