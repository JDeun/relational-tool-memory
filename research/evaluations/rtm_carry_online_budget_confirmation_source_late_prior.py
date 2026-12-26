"""R5645. A supervised count sample from the fitted late-change prior."""

from numbers import Integral

import numpy as np
import rtm_carry_online_budget_confirmation_source_split as split

PATHS = (
    (35,),
    (37,),
    (39,),
    (41,),
    (43,),
    (45,),
    (33, 47),
    (35, 45),
    (37, 43),
    (39, 41),
)
PRIOR = np.array([1 / 12] * 6 + [1 / 8] * 4)
SHAPE = (33, 9, 9)
N = 3072


def prior(grid, q):
    """Return the count, path and current-class joint using supplied fitted rates."""
    grid = np.asarray(grid)
    expected = np.indices(SHAPE).reshape(3, -1).T
    if grid.dtype.kind not in "iu" or not np.array_equal(grid, expected):
        raise ValueError("Expected the complete lexicographic (32,8,8) count grid")
    rows = split.grid()
    fine = split.distribution(rows, q, PATHS, PRIOR)
    a, b, c, d = rows.T
    index = np.ravel_multi_index((a + b, c, d), SHAPE)
    joint = np.zeros((len(grid), len(PATHS), 2))
    np.add.at(joint, index, fine)
    np.testing.assert_allclose(
        joint.sum(0), np.repeat(PRIOR[:, None] / 2, 2, axis=1), rtol=0, atol=1e-12
    )
    return joint


def sample(joint, seed):
    """Draw marginal frequencies and retain the conditional label at every row."""
    joint = np.asarray(joint, dtype=float)
    if (
        not isinstance(seed, Integral)
        or isinstance(seed, bool)
        or seed not in (0, 1, 2)
        or joint.shape != (2673, len(PATHS), 2)
        or not (joint >= 0).all()
        or not abs(joint.sum() - 1) < 1e-12
    ):
        raise ValueError("Invalid training law or seed")
    mass = joint.sum((1, 2))
    if not (mass > 0).all():
        raise ValueError("Undefined target on an empty row")
    classes = joint.sum(1)
    target = classes[:, 1] / classes.sum(1)
    rng = np.random.default_rng(np.random.SeedSequence([5645, seed]))
    counts = rng.multinomial(N, mass).astype(np.int64, copy=False)
    return counts, target
