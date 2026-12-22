"""R7872. Exact binomial grid bounds and explicit record-order replay."""

from math import comb

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memowhichside_verify import _votes


def _audit(p, denom):
    return tuple(comb(12, k) * p**k * (denom - p) ** (12 - k) for k in range(13))


def _tails(old, new):
    # Integer counts for B-A >= t, including t=0 and the impossible t=13,14.
    counts = [0] * 15
    for t in range(12, -1, -1):
        counts[t] = counts[t + 1] + sum(old[i] * new[i + t] for i in range(13 - t))
    return counts


def _bounds():
    # Each audit has 200 equally likely outcomes. Both the probability
    # and the error gap are retained as integers until after selection.
    weights = [_audit(i, 200) for i in range(101)]
    denom = 200**25
    upper = [0] * 13
    lower = [0] * 13
    for i, old in enumerate(weights):
        for j in range(min(100, i + 1) + 1):
            tails = _tails(old, weights[j])
            for k in range(13):
                n = tails[k + 1]
                if j <= i:
                    lower[k] = max(lower[k], (i - j) * n)
                if i < 100 and j >= 1:
                    # This corner (i,j) belongs to cell (i,j-1).
                    upper[k] = max(upper[k], (i + 2 - j) * n)
    t = next(i for i, u in enumerate(upper, 1) if 100 * u <= denom)
    return t, np.array([u / denom for u in upper]), np.array([l / denom for l in lower])


def _policy():
    t, upper, lower = _bounds()
    reverse = []
    for a, b in _RATES:
        n = _tails(_audit(a, 20), _audit(b, 20))
        # Keep both strict wins and half credit for audit ties in arm two.
        denom = 20**24
        reverse.append(
            [
                n[t] / denom,
                0.0,
                (n[0] + n[1]) / (2 * denom),
                n[t - 1] / denom,
                n[t + 1] / denom,
                float(a < b) + 0.5 * (a == b),
            ]
        )
    return {
        "upper": upper,
        "lower": lower,
        "threshold": np.asarray(t),
        "reverse": np.array(reverse),
    }


def _scores(z, reverse):
    v = _votes(z["vote"], (2, 64, 2, 2, 2, 15))
    points = np.zeros((2, 16, 5, 15, 6))
    clean = np.zeros((2, 16, 15))
    wrong = np.zeros_like(clean)
    rates = np.asarray(_RATES)

    def count(t, order, first, last):
        choice = v[:, :, order, first, last]
        score = (choice == 1 - 2 * t).astype(int) * 2 + (choice == 0)
        return score.reshape(2, 16, 4, 15).sum(2)

    for t, j, h, b in np.ndindex(2, 2, 2, 2):
        normal = count(t, j, h, b)
        swapped = count(t, 1 - j, b, h)
        if b == t:
            if h == t:
                clean += normal
            else:
                wrong += normal
        left, right = np.where([h != t, b != t], rates, 20 - rates).T
        mass = (left * right)[:, None, None]
        points += mass * (
            normal[:, :, None, :, None] * (1 - reverse[:, None, :])
            + swapped[:, :, None, :, None] * reverse[:, None, :]
        )
    # Two truths, two orders, four tools, and two points per correct decision.
    groups = points / (32 * 400)
    return {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "clean": clean / 32,
        "wrong": wrong / 32,
    }


def verify(z, x, y):
    expected = _policy()
    _check({k: x[k] for k in expected}, expected)
    result = _scores(z, expected["reverse"])
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memorevisebound_policy as p

    sources = (7861, 7870, 7871)
    paths = (p.src.file(7861, "policy"), p.DEST, p.file(7871, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7872,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Evaluate both grid extrema and the first passing threshold with exact integer binomial counts. Swap physical observations in both time orders and enumerate all errors.",
    }
    if save:
        p.io.save(p.file(7872, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
