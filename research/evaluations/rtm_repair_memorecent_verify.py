"""R7649. Independent multinomial replay audit for old and recent histories."""

from fractions import Fraction
from itertools import product
from math import factorial, prod

import numpy as np
from rtm_repair_apimemo_verify import _check

_ASSUMED = ((70, 5, 5, 20), (51, 24, 24, 1))
_ACTUAL = ((54, 6, 6, 14), (42, 18, 18, 2), (45, 15, 15, 5))
_BINS = tuple(n for n in product(range(5), repeat=4) if sum(n) == 4)


def _likelihood(n, weights):
    return prod(w**count for w, count in zip(weights, n, strict=True))


def _preference(difference):
    return 1 + (difference > 0) - (difference < 0)


def _compressed():
    # Compare the posterior odds directly. A 0.0625 joint error has
    # posterior high-state mass 21/76, or high-to-low odds of 21/55.
    likelihood = [tuple(_likelihood(n, weights) for weights in _ASSUMED) for n in _BINS]
    cov = [_preference(a * d - b * c) for a, b, c, d in _BINS]
    picks = np.empty((len(_BINS), len(_BINS), 5), np.int8)
    for i, (h, l) in enumerate(likelihood):
        for j, (u, v) in enumerate(likelihood):
            # The discount gives a prior odds ratio (3h+l)/(h+3l).
            picks[i, j] = (
                _preference(55 * u * (3 * h + l) - 21 * v * (h + 3 * l)),
                _preference(55 * u - 21 * v),
                _preference(55 * u * h - 21 * v * l),
                cov[i],
                cov[j],
            )
    return picks


def decisions():
    index = {counts: k for k, counts in enumerate(_BINS)}
    positions = np.array(
        [
            index[tuple(seq.count(i) for i in range(4))]
            for seq in product(range(4), repeat=4)
        ]
    )
    return _compressed()[positions[:, None], positions[None, :]]


def _mass():
    multiplicity = [factorial(4) // prod(map(factorial, n)) for n in _BINS]
    weights = np.array(
        [
            [m * _likelihood(n, env) for m, n in zip(multiplicity, _BINS, strict=True)]
            for env in _ACTUAL
        ],
        np.int64,
    )
    np.testing.assert_array_equal(weights.sum(1), 80**4)
    return weights


def _clean(vote):
    if (
        vote.shape != (2, 64, 8, 4, 17)
        or vote.dtype.kind != "i"
        or vote.min() < -1
        or vote.max() > 1
    ):
        raise ValueError("Expected two 64-task four-world panels of signed votes")
    # One sign for swapping either of the left/right candidate lists
    # and another for differing latent tools. Ties contribute half.
    world = np.array([1, -1, -1, 1])
    targets = np.outer(np.tile(world, 2), world)
    return (1 + vote * targets[None, None, :, :, None]).mean(axis=(1, 2, 3)) / 2


def recount(x):
    clean = _clean(np.asarray(x["vote"]))
    mass = _mass()
    # No rounding before normalizing. Even a constant decision of two
    # sums to only 2 * 80**8, within int64.
    total = np.einsum("hi,ijk,nj->hnk", mass, _compressed(), mass)
    restore = np.empty((3, 3, 9))
    calls = np.empty_like(restore)
    quarter = Fraction(1, 4)
    for old, now in np.ndindex(3, 3):
        both = Fraction(_ACTUAL[now][3], 80)
        best = Fraction(_preference(both - Fraction(1, 16)), 2)
        estimated = [Fraction(int(t), 2 * 80**8) for t in total[old, now]]
        for k, a in enumerate((*estimated, quarter, 1, 0, best)):
            if_match = (1 - a) * Fraction(1, 3)
            calls[old, now, k] = 1 + quarter * a + (1 - quarter) * if_match
            restore[old, now, k] = 1 - quarter + a * both + if_match * (quarter - both)
    # After the compulsory first check at most one error remains.
    # Since true worlds are balanced, a residual error reverses the
    # target without changing the marginal distribution of the ledger.
    response = 0.5 + (2 * restore[..., None, None] - 1) * (clean - 0.5)
    return {"restore": restore, "response": response, "calls": calls}


def verify(x, z, y):
    _check({"preferMismatch": z["preferMismatch"]}, {"preferMismatch": decisions()})
    result = recount(x)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memoaux_data as src
    import rtm_repair_memorecent_policy as p

    sources = (7644, 7647, 7648)
    paths = (src.file(7644, "policy"), p.file(7647, "policy"), p.file(7648, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    return {
        "run": 7649,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Check all ordered histories using exact posterior odds on 35 count patterns. Sum multinomial mass and recover four-world response from the probability of ledger restoration.",
    }, result


if __name__ == "__main__":
    import rtm_repair_memorecent_policy as p

    p.io.save(p.file(7649, "verify"), *report())
