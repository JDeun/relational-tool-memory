"""Select up to one paid binary diagnostic before two delivery predictions.

States, tasks and probe responses are public hypotheses, never the actual state.
Ties within TOL of the maximum favor skipping, then the lower probe index.
Predicted pairs use lexicographic order under the same conditional tolerance.
"""

import numpy as np

TOL = 1e-12


def _probability(p):
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 64:
        raise ValueError("Expected [batch,64] state probabilities")
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid state probability")
    if not np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-8):
        raise ValueError("Expected normalized state probabilities")
    return p


def _binary(values, size, k):
    x = np.asarray(values)
    if x.shape != (size, k, 64) or not ((x == 0) | (x == 1)).all():
        raise ValueError(f"Expected binary [batch,{k},64] responses")
    return x.astype(np.intp, copy=False)


def _labels(tasks, size):
    x = _binary(tasks, size, 2)
    return 2 * x[:, 0] + x[:, 1]


def _first(scores, mass):
    """First near-maximizer, using the probability mass of each response."""
    near = scores >= scores.max(axis=-1, keepdims=True) - TOL * mass
    return near.argmax(axis=-1)


def _best(p, labels, response=None):
    """Aggregate ordered task pairs in each branch. Impossible branches pay zero."""
    branches = 1 if response is None else 2
    bins = labels + (4 * branches) * np.arange(len(p))[:, None]
    if response is not None:
        bins += 4 * response
    joint = np.bincount(
        bins.ravel(), weights=p.ravel(), minlength=len(p) * branches * 4
    ).reshape(len(p), branches, 4)
    # Reward 3 for an exact pair, 1 for Hamming distance one and 0 otherwise.
    scores = 3 * joint + joint[..., [1, 0, 3, 2]] + joint[..., [2, 3, 0, 1]]
    mass = joint.sum(axis=-1, keepdims=True)
    index = _first(scores, mass)
    weighted = np.take_along_axis(scores, index[..., None], axis=-1)
    # Normalizing by all mass also covers small floating-point summation errors.
    total = weighted.sum(axis=(1, 2)) / mass.sum(axis=(1, 2))
    return index[:, 0], np.minimum(total, 3.0)


def choose(p, tasks):
    """Return the two ordered binary predictions maximizing conditional payoff."""
    p = _probability(p)
    index, _ = _best(p, _labels(tasks, len(p)))
    return np.column_stack(divmod(index, 2))


def _evaluate(p, tasks, probes, fees, prune):
    p = _probability(p)
    labels = _labels(tasks, len(p))
    probes = _binary(probes, len(p), 3)
    fees = np.asarray(fees, dtype=np.float64)
    if fees.shape != (len(p), 3) or not np.isfinite(fees).all() or (fees < 0).any():
        raise ValueError("Expected finite nonnegative fees [batch,3]")
    net = np.full((len(p), 4), -np.inf)
    net[:, 0] = _best(p, labels)[1]
    counts = np.zeros(len(p), dtype=np.intp)
    for j in range(3):
        if not prune:
            net[:, j + 1] = _best(p, labels, probes[:, j])[1] - fees[:, j]
            continue
        # Even perfect information cannot give more than 3 points. An earlier
        # action at or above this upper bound dominates, also on exact ties.
        active = np.flatnonzero(net[:, : j + 1].max(axis=1) < 3.0 - fees[:, j])
        if len(active):
            reward = _best(p[active], labels[active], probes[active, j])[1]
            net[active, j + 1] = reward - fees[active, j]
            counts[active] += 1
    return net, counts


def values(p, tasks, probes, fees):
    """Return all four expected net payoffs, starting with the skip action."""
    return _evaluate(p, tasks, probes, fees, False)[0]


def plan(p, tasks, probes, fees, *, return_counts=False):
    """Choose -1 for skip or 0..2. Optional counts are paid actions evaluated."""
    net, counts = _evaluate(p, tasks, probes, fees, True)
    actions = _first(net, 1.0) - 1
    return (actions, counts) if return_counts else actions


def condition(p, probes, action, outcome):
    """Condition on the selected probe only. Skipping uses (-1, -1)."""
    p = _probability(p)
    probes = _binary(probes, len(p), 3)
    a = np.asarray(action)
    y = np.asarray(outcome)
    for x, bound in ((a, 3), (y, 2)):
        if (
            x.shape != (len(p),)
            or not np.issubdtype(x.dtype, np.integer)
            or ((x < -1) | (x >= bound)).any()
        ):
            raise ValueError("Invalid action or observation")
    if np.any((a == -1) != (y == -1)):
        raise ValueError("Only skipped actions require outcome -1")
    rows = np.flatnonzero(a >= 0)
    restricted = p[rows] * (probes[rows, a[rows]] == y[rows, None])
    mass = restricted.sum(axis=1, keepdims=True)
    if np.any(mass == 0):
        raise ValueError("Observed response has zero probability")
    result = p.copy()
    result[rows] = restricted / mass
    return result
