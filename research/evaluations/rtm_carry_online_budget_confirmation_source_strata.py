"""R5638. Three sampling designs on one finite pool of potential checks."""

import numpy as np

SIZES = (128, 2048, 32768)
STRATA = ("low", "high")
DESIGNS = ("highTilt", "lowTilt", "uniform")
ROWS = 17**3


def _split(rng, history, distance):
    """Complete the lower half with a uniform subset of tied observations."""
    half = int(history.sum() // 2)
    cumulative = np.bincount(distance, weights=history).cumsum()
    boundary = int(np.searchsorted(cumulative, half))
    low = np.where(distance < boundary, history, 0)
    tied = distance == boundary
    low[tied] = rng.multivariate_hypergeometric(history[tied], half - int(low.sum()))
    strata = np.stack((low, history - low))
    if not (strata.sum(1) == half).all() or (strata < 0).any():
        raise ArithmeticError("Invalid split at the sample median")
    return strata


def _select(rng, population, count):
    """Without replacement, in C order, preserving all original axes."""
    return rng.multivariate_hypergeometric(population.ravel(order="C"), count).reshape(
        population.shape
    )


def sample(joint, actual, grid, env, size, repeat):
    """Return stratum × row counts and design × stratum × row × bit counts.

    K=size checks come from N=4K histories. Only the final segment's
    deviation is used to define strata, before any bit is generated.
    """
    joint = np.asarray(joint, dtype=float)
    actual = np.asarray(actual, dtype=float)
    grid = np.asarray(grid)
    if (
        any(
            not isinstance(v, (int, np.integer)) or isinstance(v, bool)
            for v in (env, size, repeat)
        )
        or env not in (0, 1)
        or size not in SIZES
        or repeat < 0
        or grid.shape != (ROWS, 3)
        or grid.dtype.kind not in "iu"
        or not ((0 <= grid) & (grid <= 16)).all()
        or not np.array_equal(grid @ [289, 17, 1], np.arange(ROWS))
        or joint.ndim != 3
        or joint.shape[0] != ROWS
        or joint.shape[1:] not in ((3, 2), (5, 2))
        or not (joint >= 0).all()
        or not abs(joint.sum() - 1) < 1e-12
        or actual.shape != (2,)
        or not ((actual >= 0) & (actual <= 1)).all()
    ):
        raise ValueError("Invalid R5638 draw index, history grid or probability law")

    rng = np.random.default_rng(np.random.SeedSequence([5638, env, size, repeat]))
    mass = joint.sum((1, 2))
    history = rng.multinomial(4 * size, mass)
    distance = np.abs(grid[:, 2].astype(int) - 3)
    strata = _split(rng, history, distance)

    # Rows of zero mass carry no information. Leave their rates at zero.
    rate = np.divide(
        joint.sum(1) @ actual, mass, out=np.zeros_like(mass), where=mass > 0
    )
    ones = rng.binomial(strata, np.clip(rate, 0, 1))
    pool = np.stack((strata - ones, ones), axis=-1)

    # Draw low then high for each tilt, then draw globally. Every design
    # starts from the full pool of the same potential observations.
    selected = np.empty((3, *pool.shape), dtype=np.int64)
    for j, low in enumerate((size // 4, 3 * size // 4)):
        selected[j, 0] = _select(rng, pool[0], low)
        selected[j, 1] = _select(rng, pool[1], size - low)
    selected[2] = _select(rng, pool, size)
    if (
        (selected < 0).any()
        or (selected > pool).any()
        or not (selected.sum((1, 2, 3)) == size).all()
    ):
        raise ArithmeticError("Selections do not match the finite pool or budget")
    return strata.astype(np.int64, copy=False), selected
