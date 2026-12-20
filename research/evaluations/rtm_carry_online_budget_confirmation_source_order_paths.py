"""R5725. Enumerate the history law and the following order-change events."""

from numbers import Real

import numpy as np


def enumerate_paths(catalog, rate):
    """Joint mass of each state path (lexicographic) and each input history.

    The fourth state has no history emission. Its events are drawn separately
    with events(), conditional on that final state.
    """
    catalog = np.asarray(catalog)
    if (
        catalog.shape != (64, 2, 3)
        or catalog.dtype.kind not in "iub"
        or not ((catalog == 0) | (catalog == 1)).all()
        or len(np.unique(catalog.reshape(64, 6), axis=0)) != 64
    ):
        raise ValueError("Expected 64 distinct binary direction histories")
    if not isinstance(rate, Real) or isinstance(rate, bool) or not 0 <= rate <= 1:
        raise ValueError("Expected a switching probability in [0,1]")
    paths = np.array(list(np.ndindex(2, 2, 2, 2)))
    switch = paths[:, 1:] != paths[:, :-1]
    r = float(rate)
    prior = 0.5 * np.where(switch, r, 1 - r).prod(axis=1)
    # A specific pair of directions has probability 1/4 under independence.
    # Only the two equal pairs occur in the coupled state, each with mass 1/2.
    matches = catalog[:, 0] == catalog[:, 1]
    emission = np.where(paths[:, None, :3] == 1, 0.5 * matches[None], 0.25)
    return prior[:, None] * emission.prod(axis=2)


def events():
    """Return event mass by state, two target changes, probe bit and anchor change.

    Events follow np.ndindex(3,2,2) over mode, sentinel flip and target flip.
    Modes are stable, anchor-only and shared. Column zero of moved denotes the
    historical target. The probe asks only about the historical sentinel.
    """
    mode, sentinel, target = np.array(list(np.ndindex(3, 2, 2))).T
    # Three equiprobable modes. Coupling leaves two flip pairs per mode.
    prob = np.stack((np.full(12, 1 / 12), (sentinel == target) / 6))
    shared = mode == 2
    moved = shared[:, None] & (target[:, None] == np.arange(2))
    yes = shared & (sentinel == 0)
    active = mode != 0
    return prob, moved, yes, active
