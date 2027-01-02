"""R7679. Closed-form verification of partial feedback and shared checks."""

from fractions import Fraction as F
from math import comb

import numpy as np
from rtm_repair_apimemo_verify import _check

_Q = (F(9, 10), F(1, 2), F(1, 10))
_NONE = F(61, 100) ** 2
_BOTH = F(39, 100) ** 2
_TRANSFER = _NONE * _BOTH
_CORRECT = F(57, 61)


def _same(q):
    # Given two disagreements, each preferred source gives the correct
    # reply with probability 31/39. Independent source noise attenuates
    # the correlation of the two preferences by (23/39)^2.
    return (1 + (2 * q - 1) * F(23, 39) ** 2) / 2


def _binomial(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def _follow(n, q):
    # A pair supplies one usable comparison in either orientation of
    # (0,2). Condition on its count before integrating the majority vote.
    useful = 2 * _TRANSFER
    s = _same(q)
    result = F(0)
    for m in range(n + 1):
        majority = sum(_binomial(m, k, s) for k in range(m // 2 + 1, m + 1))
        if m % 2 == 0:
            majority += _binomial(m, m // 2, s) / 2
        result += _binomial(n, m, useful) * majority
    return result


def _rates(follow, q):
    # The fixed allocation leaves a single unchecked reply. In a transfer,
    # the event with no disagreement loses a check, while the one with
    # two disagreements gains a check with probability one.
    fixed = (1 - _BOTH) * _CORRECT + _BOTH / 2
    coin = fixed + _TRANSFER * (_CORRECT**2 - _CORRECT + F(1, 2))
    # Only C=2 events paired with C>0 must choose the remaining source.
    lift = _BOTH * (1 - _NONE) * (_same(q) - F(1, 2))
    restore = (
        coin + (2 * follow - 1) * lift,
        coin,
        fixed,
        coin + lift,
        coin - lift,
        coin + abs(lift),
    )
    # A completely unchecked event can have two wrong agreeing replies.
    extra = _TRANSFER * (1 - _CORRECT) ** 2
    parity = tuple(x + (0 if j == 2 else extra) for j, x in enumerate(restore))
    return restore, parity


def _clean(vote):
    if (
        vote.shape != (2, 64, 8, 4, 20)
        or vote.dtype.kind != "i"
        or vote.min() < -1
        or vote.max() > 1
    ):
        raise ValueError("Invalid signed parity votes")
    sign = np.array([1, -1, -1, 1])
    target = np.outer(np.tile(sign, 2), sign)
    return (1 + vote * target[None, None, :, :, None]).mean(axis=(1, 2, 3)) / 2


def recount(x):
    clean = _clean(np.asarray(x["vote"]))
    restore = np.empty((3, 3, 6))
    parity = np.empty_like(restore)
    learning = np.empty((9, 3, 6))
    for h, p in enumerate(_Q):
        probabilities = [_follow(n, p) for n in range(9)]
        for n, a in enumerate(probabilities):
            learning[n, h] = _rates(a, p)[0]
        for i, q in enumerate(_Q):
            restore[h, i], parity[h, i] = _rates(probabilities[-1], q)
    # Simultaneously flipping both hidden rules leaves the target intact.
    # Only the parity of the errors affects balanced four-world accuracy.
    response = 0.5 + (2 * parity[..., None, None] - 1) * (clean - 0.5)
    return {
        "restore": restore,
        "parity": parity,
        "calls": np.full_like(restore, 3.0),
        "response": response,
        "learning": learning,
    }


def verify(x, z, y):
    k = np.arange(-8, 9)
    _check({"follow": z["follow"]}, {"follow": (1 + np.sign(k)) / 2})
    result = recount(x)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memopartial_policy as p
    import rtm_repair_memosymmetry_data as src

    sources = (7674, 7677, 7678)
    paths = (src.file(7674, "policy"), p.file(7677, "policy"), p.file(7678, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7679,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Condition on the binomial count of informative pairs, integrate the source majority, and check restoration, parity and the learning curve by allocation class.",
    }
    if save:
        p.io.save(p.file(7679, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
