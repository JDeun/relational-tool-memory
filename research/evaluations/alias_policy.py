"""Exact decision rule shared by the alias matching models.

Column p of the posterior corresponds to the p-th permutation in itertools
order, mapping alias indices to role indices. A correct assignment is worth
one point per role plus one point for a correct ordered pair. Ties within
1e-10 of the maximum favor skipping, then the lowest probe index, and the
lexicographically first pair for the final assignment.
"""

from functools import lru_cache
from itertools import permutations
from math import factorial

import numpy as np

TOL = 1e-10
_WIDTH = {factorial(n): n for n in range(2, 6)}


@lru_cache(maxsize=4)
def _tables(n):
    table = np.array(list(permutations(range(n))), dtype=np.intp)
    return table, np.argsort(table, axis=1).T.copy()


def _distribution(posterior):
    p = np.asarray(posterior, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] not in _WIDTH:
        raise ValueError("Expected one probability per permutation of 2 to 5 roles")
    if (
        not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected nonnegative normalized posterior rows")
    return p, _WIDTH[p.shape[1]]


def _indices(values, shape, n, minimum=0):
    x = np.asarray(values)
    if (
        x.shape != shape
        or not np.issubdtype(x.dtype, np.integer)
        or (x < minimum).any()
        or (x >= n).any()
    ):
        raise ValueError("Unexpected index, dtype or shape")
    return x.astype(np.intp, copy=False)


def _pair_ids(tasks, size, n):
    t = _indices(tasks, (size, 2), n)
    if (t[:, 0] == t[:, 1]).any():
        raise ValueError("Requested roles must differ")
    _, inverse = _tables(n)
    return inverse[t[:, 0]] * n + inverse[t[:, 1]]


def _best(p, pair_ids, n, response=None, *, exact=False):
    # Bin probability by batch row, observed response and true ordered pair.
    # The winning unnormalized utility is already weighted by branch mass.
    width = 1 if response is None else n
    group = np.arange(len(p))[:, None] * width
    if response is not None:
        group = group + response
    index = group * (n * n) + pair_ids
    joint = (
        np.bincount(index.ravel(), weights=p.ravel(), minlength=len(p) * width * n * n)
        .astype(np.float64, copy=False)
        .reshape(len(p), width, n, n)
    )
    first = joint.sum(axis=-1, keepdims=True)
    second = joint.sum(axis=-2, keepdims=True)
    mass = first.sum(axis=-2)
    utility = joint + first + second
    diag = np.arange(n)
    utility[..., diag, diag] = -np.inf
    flat = utility.reshape(len(p), width, n * n)
    # Scale the tolerance so that every positive branch uses the same
    # conditional decision as choose(update(...)). Empty branches add zero.
    best = (flat >= flat.max(axis=-1, keepdims=True) - TOL * mass).argmax(axis=-1)
    if exact:
        return flat.argmax(axis=-1), flat.max(axis=-1).sum(axis=1)
    payoff = np.take_along_axis(flat, best[..., None], axis=-1)[..., 0]
    return best, payoff.sum(axis=1)


def choose(posterior, tasks):
    """Return the optimal distinct aliases for each row's two desired roles."""
    p, n = _distribution(posterior)
    pairs = _pair_ids(tasks, len(p), n)
    best, _ = _best(p, pairs, n)
    return np.column_stack(divmod(best[:, 0], n))


def assess(posterior, tasks, codes, *, exact=False):
    """Gross payoff [B,n+1] for skipping then probing aliases 0 through n-1."""
    p, n = _distribution(posterior)
    c = _indices(codes, (len(p), n), n)
    pairs = _pair_ids(tasks, len(p), n)
    table, _ = _tables(n)
    gross = np.empty((len(p), n + 1), dtype=np.float64)
    gross[:, 0] = _best(p, pairs, n, exact=exact)[1]
    for alias in range(n):
        response = c[:, table[:, alias]]
        gross[:, alias + 1] = _best(p, pairs, n, response, exact=exact)[1]
    return gross


def plan(posterior, tasks, codes, costs):
    """Return a single probe alias per row, or -1 when skipping is optimal."""
    net = assess(posterior, tasks, codes)
    fee = np.asarray(costs, dtype=np.float64)
    if fee.shape != (len(net),) or not np.isfinite(fee).all():
        raise ValueError("Expected one finite cost per example")
    net[:, 1:] -= fee[:, None]
    return (net >= net.max(axis=1, keepdims=True) - TOL).argmax(axis=1) - 1


def update(posterior, codes, action, outcome):
    """Condition on a noiseless response. For a skip both indices are -1."""
    p, n = _distribution(posterior)
    c = _indices(codes, (len(p), n), n)
    a = _indices(action, (len(p),), n, minimum=-1)
    y = _indices(outcome, (len(p),), n, minimum=-1)
    keep = np.flatnonzero(a >= 0)
    if not np.array_equal(a < 0, y < 0):
        raise ValueError("Skipped probes require the -1 response marker")
    table, _ = _tables(n)
    role = table.T[a[keep]]
    match = c[keep[:, None], role] == y[keep, None]
    restricted = p[keep] * match
    mass = restricted.sum(axis=1, keepdims=True)
    if (mass == 0).any():
        raise ValueError("The observed response has zero posterior probability")
    result = p.copy()
    result[keep] = restricted / mass
    return result
