"""Optimal three-query trees for eight correlated binary sources."""

from math import comb

import numpy as np

_BITS = 1 << np.arange(8)
_STATES = np.arange(256)
_PARITY = np.array([(-1) ** i.bit_count() for i in range(256)], dtype=float)
_WALSH = _PARITY[np.bitwise_and.outer(_STATES, _STATES)]


def _noise_moment(order):
    """Mean product of error signs on any fixed subset of distinct calls."""
    return sum(
        (-1) ** k * comb(order, k) * comb(24 - order, 6 - k) for k in range(order + 1)
    ) / comb(24, 6)


# Product of two source signs corresponds to XOR of their bit masks. For the
# last query, the eight targets times eight actions need only 29 unique masks.
_PRODUCT, _INDEX = np.unique(np.bitwise_xor.outer(_BITS, _BITS), return_inverse=True)
_LAST = _INDEX.reshape(8, 8) + 8
_MASKS = np.concatenate((_BITS, _PRODUCT))
_COEFS = np.array(
    [[_noise_moment(k)] * 8 + [_noise_moment(k + 1)] * len(_PRODUCT) for k in range(3)]
)

# Compute each unordered first pair once. Restore the observed order of its
# two outcomes before choosing the second query (which may depend on the first).
_A, _B = np.triu_indices(8)
_MA = _BITS[_A, None] ^ _MASKS
_MB = _BITS[_B, None] ^ _MASKS
_MAB = _MA ^ _BITS[_B, None]
_PATH = np.empty((8, 8, 2, 2), dtype=np.int64)
for _i, (_a, _b) in enumerate(zip(_A, _B, strict=True)):
    _ordered = np.arange(4).reshape(2, 2) + 4 * _i
    _PATH[_b, _a] = _ordered.T
    _PATH[_a, _b] = _ordered


def _scores(priors):
    """Return each final action's unnormalized contribution above four hits.

    With signs X for sources and Y for answers, the joint mass of three
    answers given X is E[prod(1 + Y_j X_j E_j)] / 8 over the error signs E.
    Its signed moment for each target bit thus has form (U + Y_3 V) / 8.
    Summing the two possible third answers uses |U+V| + |U-V| = 2 max(|U|,|V|).
    Each optimal bit contributes half its absolute signed mass plus half its
    probability mass. The latter sums to four over the whole tree.
    """
    moments = priors @ _WALSH
    base = moments[:, None, _MASKS] * _COEFS[0]
    a = moments[:, _MA] * _COEFS[1]
    b = moments[:, _MB] * _COEFS[1]
    ab = moments[:, _MAB] * _COEFS[2]
    terms = np.stack(
        (base + a + b + ab, base + a - b - ab, base - a + b - ab, base - a - b + ab),
        axis=2,
    )
    np.abs(terms, out=terms)
    targets = terms[..., None, :8]
    crossed = np.take(terms, _LAST, axis=-1)
    np.maximum(crossed, targets, out=crossed)
    return crossed.sum(-1) / 8


def _best(scores):
    """First admissible action within tolerance of the optimum on each row."""
    selected = (scores >= scores.max(-1, keepdims=True) - 1e-12).argmax(-1)
    value = np.take_along_axis(scores, selected[..., None], axis=-1)[..., 0]
    return value, selected


def _solve(priors, mode):
    scores = _scores(priors)
    query = np.arange(8)
    unused = (query != _A[:, None]) & (query != _B[:, None])
    if mode == "distinct":
        scores = np.where(unused[:, None, :], scores, -np.inf)
    elif mode == "repeat":
        # A repeated first pair already guarantees fewer than three distinct
        # queries. Otherwise the last query must revisit one of the first two.
        illegal = unused & (_A != _B)[:, None]
        scores = np.where(illegal[:, None, :], -np.inf, scores)
    after_two, third = _best(scores.reshape(len(priors), -1, 8))
    second_values = after_two[:, _PATH].sum(-1).swapaxes(2, 3)
    if mode == "distinct":
        second_values[:, query, :, query] = -np.inf
    after_one, second = _best(second_values)
    value, root = _best(after_one.sum(-1))
    rows = np.arange(len(priors))
    children = second[rows, root]
    branches = _PATH[root[:, None], children, [0, 1]]
    leaves = third[rows[:, None, None], branches].reshape(len(priors), 4)
    return value + 4, np.column_stack((root, children, leaves))


def plan(prior, mode):
    """Plan over (..., 256) priors with little-endian policy bits.

    Return expected correct counts (...) and queries (..., 7) in breadth-first
    order. Distinct and repeat constrain every realized path separately.
    The planner conditions on this group's outcomes alone.
    """
    if mode not in ("distinct", "free", "repeat"):
        raise ValueError("Expected distinct, free or repeat")
    p = np.asarray(prior, dtype=np.float64)
    if (
        p.shape[-1:] != (256,)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(-1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected normalized nonnegative 256-state probabilities")
    flat = p.reshape(-1, 256)
    values = np.empty(len(flat))
    trees = np.empty((len(flat), 7), dtype=np.int64)
    for start in range(0, len(flat), 64):
        chunk = slice(start, start + 64)
        values[chunk], trees[chunk] = _solve(flat[chunk], mode)
    return values.reshape(p.shape[:-1]), trees.reshape((*p.shape[:-1], 7))
