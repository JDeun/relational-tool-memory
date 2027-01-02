"""R5671. Integrate fixed archive inspection policies under each evaluation law."""

from math import comb

import numpy as np


def _graph(states, child, actions):
    if (
        states.ndim != 2
        or states.shape[1] != 5
        or not len(states)
        or states.dtype.kind not in "iu"
        or child.shape != (len(states), 2, 2)
        or child.dtype.kind != "i"
        or actions.ndim != 2
        or not len(actions)
        or actions.shape[1] != len(states)
        or actions.dtype.kind not in "iu"
        or not ((0 <= actions) & (actions <= 2)).all()
    ):
        raise ValueError(
            "Expected integer states, two binary branches and complete policies"
        )
    n = int(states[:, 0].max())
    # The six counts (x, a-x, K-a, z, c-z, n-K-c) partition the archive.
    if len(states) != comb(n + 5, 5) or not ((0 <= states) & (states <= n)).all():
        raise ValueError("Incomplete archive state space")
    k, a, x, c, z = states.astype(np.intp, copy=False).T
    if not ((x <= a) & (a <= k) & (z <= c) & (c <= n - k)).all():
        raise ValueError("Infeasible inspection counts")
    side = n + 1
    key = np.ravel_multi_index((k, a, x, c, z), (side,) * 5)
    if len(np.unique(key)) != len(states):
        raise ValueError("Repeated archive state")
    for branch, available in enumerate((a < k, c < n - k)):
        if (actions[:, ~available] == branch + 1).any():
            raise ValueError("Policy inspects an exhausted category")
        if (child[~available, branch] != -1).any():
            raise ValueError("Unavailable branches require two missing child indices")
        ids = child[available, branch]
        if not ((0 <= ids) & (ids < len(states))).all():
            raise ValueError("Missing or invalid child index")
        # Increment a or c and, for the second outcome, also x or z.
        stride = side ** (2 - 2 * branch)
        expected = key[available, None] + stride * np.array([side, side + 1])
        if not np.array_equal(key[ids], expected):
            raise ValueError(
                "Child does not encode the specified inspection and outcome"
            )
    return n, k, a + c


def flow(states, child, actions, worlds):
    """Return [policy, world, state] stopped mass in the supplied state order.

    Actions 0, 1, 2 stop, inspect a mismatch, or inspect a match. Each branch
    lists children for b=0 then b=1. World columns are (b,d) = 00,01,10,11.
    """
    states, child, actions, worlds = map(np.asarray, (states, child, actions, worlds))
    n, k, depth = _graph(states, child, actions)
    if (
        worlds.ndim != 2
        or worlds.shape[1] != 4
        or not len(worlds)
        or worlds.dtype.kind not in "iuf"
        or not ((0 < worlds) & (worlds <= 1)).all()
        or not (abs(worlds.sum(axis=1, dtype=np.float64) - 1) < 1e-12).all()
    ):
        raise ValueError(
            "Expected strictly positive joint probabilities for each world"
        )
    w = worlds.astype(np.float64, copy=False)
    mismatch = w[:, 1] + w[:, 2]
    match = w[:, 0] + w[:, 3]
    rates = (
        (w[:, 1] / mismatch, w[:, 2] / mismatch),
        (w[:, 0] / match, w[:, 3] / match),
    )
    # Keep worlds contiguous for each transition. Every state is reached only
    # from the preceding depth, irrespective of the supplied row order.
    mass = np.zeros((len(states), len(actions), len(worlds)), dtype=np.float64)
    roots = depth == 0
    counts = k[roots, None]
    coefficient = np.array([comb(n, int(i)) for i in k[roots]], dtype=np.float64)
    total = mismatch + match
    root_mass = (
        coefficient[:, None]
        * (mismatch / total) ** counts
        * (match / total) ** (n - counts)
    )
    mass[roots] = root_mass[:, None, :]
    for step in range(n):
        rows = np.flatnonzero(depth == step)
        current = actions[:, rows]
        for branch, outcomes in enumerate(rates):
            policy, local = np.nonzero(current == branch + 1)
            if not len(policy):
                continue
            parent = rows[local]
            incoming = mass[parent, policy]
            mass[parent, policy] = 0
            # For fixed branch and b, the predecessor is unique. Accumulate
            # separately so paths from different choices and outcomes merge.
            for b, prob in enumerate(outcomes):
                mass[child[parent, branch, b], policy] += incoming * prob
    stopped = mass.transpose(1, 2, 0)
    if not (abs(stopped.sum(axis=-1) - 1) < 1e-12).all():
        raise ArithmeticError("Probability mass lost during archive inspection")
    return stopped
