"""R9042. Exact inference over all two-sector signed graphs and paired sign shifts."""

from itertools import combinations, product

import numpy as np

_N = 2240


def graphs():
    """Enumerate 35 partitions times 8 sign patterns per sector squared."""
    choices = np.array(list(product((-1, 1), repeat=6)), dtype=np.int64)
    result = []
    for others in combinations(range(1, 8), 3):
        # Node zero names the first sector. Fix the first sign in each
        # sector to +1 to remove the two irrelevant global sign choices.
        first = np.zeros(8, dtype=bool)
        first[[0, *others]] = True
        free = np.ones(8, dtype=bool)
        free[[0, np.flatnonzero(~first)[0]]] = False
        sign = np.ones((64, 8), dtype=np.int64)
        sign[:, free] = choices
        within = first[:, None] == first[None, :]
        result.append(sign[:, :, None] * sign[:, None, :] * within)
    return np.concatenate(result)


def _validated(g):
    g = np.asarray(g)
    if g.shape != (_N, 8, 8) or g.dtype.kind != "i":
        raise ValueError("Expected 2240 signed integer graphs of size 8")
    return g


def transition(g):
    """Indices of the 16 equiprobable moves from each graph, in input order."""
    g = np.ascontiguousarray(_validated(g), dtype=np.int64)
    lookup = {a.tobytes(): i for i, a in enumerate(g)}
    if len(lookup) != _N or any(a.tobytes() not in lookup for a in graphs()):
        raise ValueError("Expected each two-sector signed graph exactly once")
    first = g[:, 0] != 0
    left = np.nonzero(first)[1].reshape(_N, 4)
    right = np.nonzero(~first)[1].reshape(_N, 4)
    indices = np.empty((_N, 16), dtype=np.int64)
    rows = np.arange(_N)
    for k, (i, j) in enumerate(product(range(4), repeat=2)):
        flip = np.ones((_N, 8), dtype=np.int64)
        flip[rows, left[:, i]] = -1
        flip[rows, right[:, j]] = -1
        moved = flip[:, :, None] * g * flip[:, None, :]
        indices[:, k] = [lookup[a.tobytes()] for a in moved]
    return indices


def _log_mass(g, evidence, k):
    """Log likelihood relative to independent fair responses for each graph."""
    total, count = map(np.asarray, evidence)
    for m in (total, count):
        if (
            m.shape != (8, 8)
            or m.dtype.kind not in "iu"
            or not np.array_equal(m, m.T)
            or np.any(m.diagonal())
        ):
            raise ValueError("Expected symmetric integer edge data with zero diagonal")
    if (
        not 0 <= k < 1
        or np.any(np.abs(total.astype(float)) > count)
        or np.any(total % 2 != count % 2)
    ):
        raise ValueError("Invalid correlation strength, signed sum or edge count")
    # Both triangles are present. On each within-sector edge, (n +/- G*s)/2
    # counts the agreeing/disagreeing signs. Cross-sector factors cancel.
    n = np.einsum("ijk,jk->i", np.abs(g), count.astype(float))
    s = np.einsum("ijk,jk->i", g, total.astype(float))
    return 0.25 * ((n + s) * np.log1p(k) + (n - s) * np.log1p(-k))


def _normalize(log_mass):
    p = np.exp(log_mass - log_mass.max())
    return p / p.sum()


def fit(g, evidence, k):
    """Posterior over the observation-era graphs, with a uniform initial prior."""
    return _normalize(_log_mass(_validated(g), evidence, k))


def posterior(g, idx, old_evidence, recent_evidence, old_k, recent_k):
    """Return current graph probabilities before and after the recent observations."""
    g = _validated(g)
    idx = np.asarray(idx)
    if (
        idx.shape != (_N, 16)
        or idx.dtype.kind not in "iu"
        or idx.min() < 0
        or idx.max() >= _N
    ):
        raise ValueError("Expected 16 valid neighbor indices per graph")
    old = _log_mass(g, old_evidence, old_k)
    # Each two-node move is its own inverse. Neighbor rows thus also give
    # all incoming states. Keep even the smallest prior masses in log space,
    # since recent counterevidence may restore them.
    incoming = old[idx]
    peak = incoming.max(axis=1)
    moved = peak + np.log(np.exp(incoming - peak[:, None]).mean(axis=1))
    prior = np.logaddexp(old, moved) - np.log(2)
    updated = prior + _log_mass(g, recent_evidence, recent_k)
    return _normalize(prior), _normalize(updated)
