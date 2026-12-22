"""R7655. Exact reconstruction by counts of clean, single and double errors."""

from fractions import Fraction
from itertools import product
from math import comb

import numpy as np
from rtm_repair_apimemo_verify import _check

_QUARTER = Fraction(1, 4)


def _mass(n, weights):
    """Integer masses keyed by counts of 00 and 11. Merge 01 and 10."""
    clean, single, double = weights
    return {
        (a, b): comb(n, a)
        * comb(n - a, b)
        * clean**a
        * double**b
        * single ** (n - a - b)
        for a in range(n + 1)
        for b in range(n - a + 1)
    }


def _tail(rank, mass, cutoff=None):
    # Query the mass strictly ahead of and tied with each score. This
    # computes each probability independently, without a greedy ordering.
    budget = Fraction(sum(mass.values()), 4)
    result = {}
    for key, value in rank.items():
        ahead = sum(mass[k] for k, v in rank.items() if v > value)
        tied = sum(mass[k] for k, v in rank.items() if v == value)
        a = max(0, min(1, (budget - ahead) / tied))
        result[key] = Fraction(0 if cutoff is not None and value <= cutoff else a)
    return result


def _table():
    null = _mass(4, (9, 6, 1))
    # The local score is 4 * (n00 + 3 n11 - 3).
    local = _tail({(a, b): a + 3 * b for a, b in null}, null)
    if sum(null[k] * local[k] for k in null) != 16**4 * _QUARTER:
        raise ArithmeticError("The local null action is not one quarter")
    for a, b in null:
        if a + b < 4 and local[a, b] > min(local[a + 1, b], local[a, b + 1]):
            raise ArithmeticError(
                "A single to concordant replacement reduced the action"
            )

    # R7650 uses the high/low likelihood ratio. For either single
    # event the ratio is 1/3, so merging single types is exact.
    high = _mass(4, (27, 6, 7))
    low = _mass(4, (21, 18, 1))
    prior = _tail({k: Fraction(high[k], low[k]) for k in low}, low, Fraction(1, 3))
    return {k: (local[k], prior[k], _QUARTER) for k in null}


def decisions():
    actions = _table()
    return np.array(
        [actions[h.count(0), h.count(3)] for h in product(range(4), repeat=4)], float
    )


def _mean(table, current, forced=None):
    n = 4 if forced is None else 3
    mass = _mass(n, (40 + current, 40 - 2 * current, current))
    expected = [Fraction(0)] * 3
    for (a, b), weight in mass.items():
        key = a + (forced == 0), b + (forced == 3)
        for m, value in enumerate(table[key]):
            expected[m] += weight * value
    return tuple(x / 80**n for x in expected)


def _restore(action, current):
    # Relative to uniform follow-up, the slope is zero at b = 5/80.
    return [
        float(Fraction(13, 16) + (a - _QUARTER) * Fraction(current - 5, 60))
        for a in action
    ]


def _clean(vote):
    if (
        vote.shape != (2, 64, 8, 4, 17)
        or vote.dtype.kind != "i"
        or vote.min() < -1
        or vote.max() > 1
    ):
        raise ValueError("Invalid signed votes")
    contrast = np.array([1, -1, -1, 1])
    signs = np.tile(contrast, 2)[:, None] * contrast
    return (1 + vote * signs[None, None, :, :, None]).mean(axis=(1, 2, 3)) / 2


def recount(x):
    table = _table()
    restore = np.empty((21, 21, 3))
    forced = np.empty((21, 4, 3))
    for i in range(21):
        values = _mean(table, i)
        for now in range(21):
            restore[i, now] = _restore(values, now)
        for flag in range(4):
            forced[i, flag] = _restore(_mean(table, i, flag), i)
    # The first call leaves at most one residual error. A residual error
    # flips the parity label, and permutes the four balanced worlds.
    clean = _clean(np.asarray(x["vote"]))
    diagonal = restore[np.arange(21), np.arange(21)]
    response = 0.5 + (2 * diagonal[..., None, None] - 1) * (clean - 0.5)
    # With a 1/4 mismatch rate the extra check has marginal probability
    # a/4 + (3/4) (1-a)/3 = 1/4 independently of the chosen history.
    return {
        "restore": restore,
        "response": response,
        "forced": forced,
        "calls": np.full_like(restore, 1.25),
    }


def verify(x, z, y):
    _check({"action": z["action"]}, {"action": decisions()})
    values = recount(x)
    _check({k: y[k] for k in values}, values)
    return values


def report(*, save=False):
    import rtm_repair_memoaux_data as src
    import rtm_repair_memouniform_policy as p

    sources = (7644, 7653, 7654)
    paths = (src.file(7644, "policy"), p.file(7653, "policy"), p.file(7654, "score"))
    values = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7655,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Rebuild tied likelihood tails on 15 exact count classes, check the null and single-error replacements, and integrate the grid and each forced history flag.",
    }
    if save:
        p.io.save(p.file(7655, "verify"), metadata, values)
    return metadata, values


if __name__ == "__main__":
    report(save=True)
