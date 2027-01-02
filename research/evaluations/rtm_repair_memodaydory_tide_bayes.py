"""Exact one-step Bayesian reference for Tide, using only visible observations.

Each complete check reveals one XOR effect. Its fair baseline contributes
the same likelihood for every rule, so it cancels in conditioning. The
target's observed baseline converts the posterior on effects into outcomes.
"""

from fractions import Fraction
from functools import lru_cache


def _int(value, limit):
    return type(value) is int and 0 <= value < limit


def _record(call, u, s):
    if (
        type(call) is not list
        or len(call) != 3
        or type(call[0]) is not int
        or call[0] != u
        or type(call[1]) is not int
        or call[1] != s
        or not _int(call[2], 2)
    ):
        raise ValueError(
            "Expected a binary response at the specified input and setting"
        )
    return call[2]


def _check(pair, limit):
    if (
        type(pair) is not list
        or len(pair) != 2
        or type(pair[0]) is not list
        or len(pair[0]) != 3
        or not _int(pair[0][0], limit)
    ):
        raise ValueError("Expected exactly one two-setting check")
    u = pair[0][0]
    return u, _record(pair[0], u, 0) ^ _record(pair[1], u, 1)


def _effect(mask, polarity, u):
    return polarity ^ ((mask & u).bit_count() & 1)


@lru_cache(maxsize=512)
def _weights(n, h, p, flat):
    """Integer masses in common units. Modes that overlap add their mass."""
    masks = [j for j in range(1, 1 << n) if j.bit_count() in (1, 2)]
    swaps = {j for j in masks if not j & h and j.bit_count() == h.bit_count()}
    # Denominators of the fresh and swap laws are 2*len(masks) and len(swaps).
    fresh_size = 2 * len(masks)
    unit = fresh_size * len(swaps)
    weights = []
    for j in masks:
        for q in (0, 1):
            w = 1
            if not flat:
                w = len(swaps)
                if j == h:  # keep when q=p, invert otherwise
                    w += unit
                if j in swaps and q == p:
                    w += fresh_size
            weights.append((j, q, w))
    return tuple(weights)


def _condition(row, flat):
    if type(flat) is not bool:
        raise ValueError("flat must be boolean")
    if type(row) is not dict or row.keys() != {
        "n",
        "x",
        "old",
        "anchor",
        "initial",
        "options",
    }:
        raise ValueError("Unexpected Tide fields")
    n, x = row["n"], row["x"]
    if type(n) is not int or not 4 <= n <= 7:
        raise ValueError("Expected 4 to 7 variables")
    limit = 1 << n
    if not _int(x, limit) or x in (0, limit - 1):
        raise ValueError("Target must be nonempty and proper")
    a = _record(row["anchor"], x, 0)
    old = row["old"]
    if type(old) is not list or len(old) != n + 1:
        raise ValueError("Expected old zero and all singleton checks")
    known = []
    for i, pair in enumerate(old):
        u, d = _check(pair, limit)
        if u != (0 if i == 0 else 1 << (i - 1)):
            raise ValueError("Old check missing or out of order")
        known.append(d)
    p = known[0]
    h = sum((d ^ p) << i for i, d in enumerate(known[1:]))
    if h.bit_count() not in (1, 2):
        raise ValueError("Old rule is outside the mask family")
    r, e = _check(row["initial"], limit)
    if r in (0, x):
        raise ValueError("Initial check cannot reveal the target or use zero")
    options = row["options"]
    if (
        type(options) is not list
        or len(options) != 3
        or any(not _int(u, limit) or u in (x, r) for u in options)
        or len(set(options)) != 3
        or 0 not in options
        or not any(u != 0 and (u ^ x).bit_count() == 1 for u in options)
    ):
        raise ValueError("Expected three distinct legal options")
    support = [
        (j, q, w, a ^ _effect(j, q, x))
        for j, q, w in _weights(n, h, p, flat)
        if _effect(j, q, r) == e
    ]
    if not support:
        raise ValueError("Inconsistent initial check")
    return support, a ^ _effect(h, p, x)


def _risk(support, u, total):
    # Within each effect branch the optimal Brier forecast is the branch
    # frequency of ones. Weight its variance by the branch's probability.
    bins = [[0, 0], [0, 0]]
    for j, q, w, y in support:
        bins[_effect(j, q, u)][y] += w
    return sum(Fraction(z * o, z + o) for z, o in bins if z + o) / total


def profile(row, *, flat=False):
    """Return the prior, candidate Brier risks, best index and old-rule trust."""
    support, old = _condition(row, flat)
    total = sum(w for _, _, w, _ in support)
    prior = Fraction(sum(w for _, _, w, y in support if y), total)
    trust = prior if old else 1 - prior
    risks = [_risk(support, u, total) for u in row["options"]]
    return {
        "prior": float(prior),
        "risk": [float(v) for v in risks],
        "arm": risks.index(min(risks)),
        "trust": float(trust),
    }


def predict(row, pair, *, flat=False):
    """Condition on a single additional check at one of the offered inputs."""
    support, _ = _condition(row, flat)
    u, e = _check(pair, 1 << row["n"])
    if u not in row["options"]:
        raise ValueError("Check is not an offered input")
    counts = [0, 0]
    for j, q, w, y in support:
        if _effect(j, q, u) == e:
            counts[y] += w
    if not sum(counts):
        raise ValueError("Contradictory check")
    return float(Fraction(counts[1], sum(counts)))
