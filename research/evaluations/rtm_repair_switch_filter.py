"""Independent Bayes update for a noisy binary report and a switching direction."""

import numpy as np


def _numeric(x):
    a = np.asarray(x)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Expected finite real numbers")
    return a.astype(np.float64, copy=False)


def update(grid, p, seen, hazard):
    """Return neighboring prior indices and the weight on the higher index.

    p is the probability of fault 1 under the normal direction. Its complement
    applies under the reversed direction. A report (-1 if absent) is correct
    with probability 0.9. The direction may switch only after this observation.
    All three outputs have shape broadcast(p, seen).shape + (len(grid),).
    """
    grid = _numeric(grid)
    if (
        grid.ndim != 1
        or len(grid) < 2
        or grid[0] < 0
        or grid[-1] > 1
        or not (grid[1:] > grid[:-1]).all()
    ):
        raise ValueError("Expected at least two strictly increasing probabilities")
    hazard = _numeric(hazard)
    if hazard.ndim or not 0 <= hazard <= 1:
        raise ValueError("The switching probability must be a scalar in [0, 1]")
    p = _numeric(p)
    seen = _numeric(seen)
    if not ((p >= 0) & (p <= 1)).all() or not np.isin(seen, (-1, 0, 1)).all():
        raise ValueError("Expected fault probabilities and reports in {-1, 0, 1}")
    p, seen = np.broadcast_arrays(p, seen)

    # Likelihoods in tenths. Absent and uninformative reports both leave the
    # prior unchanged, so give them unit likelihood in each direction.
    normal = np.where(seen == 1, 1 + 8 * p, 9 - 8 * p)
    unchanged = (seen == -1) | (p == 0.5)
    yes = grid * np.where(unchanged, 1, normal)[..., None]
    no = (1 - grid) * np.where(unchanged, 1, 10 - normal)[..., None]
    posterior = yes / (yes + no)
    prior = (1 - hazard) * posterior + hazard * (1 - posterior)

    target = np.clip(prior, grid[0], grid[-1])
    hi = np.searchsorted(grid, target, side="left").clip(1, len(grid) - 1)
    lo = hi - 1
    fraction = (target - grid[lo]) / (grid[hi] - grid[lo])
    return lo, hi, fraction
