"""R7833. Integrate residual uncertainty over possible probe outputs."""

import ast
from collections import Counter
from fractions import Fraction
from itertools import chain

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocalc_verify import _bank
from rtm_repair_memofactor_verify import _values
from rtm_repair_memowhichside_verify import _votes


def _split(inputs, observed, choices):
    # Probe *inputs* are public. Only expression predictions enter the buckets.
    h, p, q = [chain.from_iterable(_bank(ast.literal_eval(str(x)))) for x in inputs]
    triples = Counter(zip(h, p, q, strict=True))
    return [
        [
            Counter(
                {r: n for (a, r, b), n in triples.items() if a == y and b == target}
            )
            for target in choices
        ]
        for y in observed
    ]


def _bound(left, right):
    a, b = left.total(), right.total()
    if not (a + b):
        return Fraction(0), Fraction(1, 2), 0.0
    before = min(a, b)
    # The overlap of two multisets is the irreducible minority after splitting.
    after = (left & right).total()
    return Fraction(before - after, a + b), Fraction(before, a + b), (a - b) / (a + b)


def _next(i):
    return (i // 4) * 4 + (i + 1) % 4


def _orders(value, uncertain, margin):
    out = np.zeros((2, 64, 2, 2, 10, 5), dtype=np.int8)
    for i, l, r in np.ndindex(64, 2, 2):
        j = _next(i)
        left = value[i, l], uncertain[i, l]
        right = value[j, r], uncertain[j, r]
        cmp = (left > right) - (left < right)
        out[:, i, l, r, :, 0] = cmp
        out[:, i, l, r, :, 2] = (left[1] > right[1]) - (left[1] < right[1])
        out[:, i, l, r, :, 3] = np.sign(abs(margin[:, j, r]) - abs(margin[:, i, l]))
        out[:, i, l, r, :, 4] = -cmp
    return out


def _prior(runs, h_margin):
    if runs.shape != (64, 3, 3):
        raise ValueError("Expected three inputs and two versions")
    value = np.empty((64, 2), dtype=object)
    uncertain = np.empty_like(value)
    prior = np.empty((64, 2))
    bins = []
    for i, rows in enumerate(runs):
        buckets = _split(rows[:, 0], rows[0, 1:].astype(int), rows[2, 1:].astype(int))
        bins.append(buckets)
        for j, pair in enumerate(buckets):
            value[i, j], uncertain[i, j], prior[i, j] = _bound(*pair)
    margin = np.empty((2, 64, 2, 10))
    margin[..., :9] = h_margin
    margin[..., 9] = prior
    return (
        {
            "value": value.astype(float),
            "uncertain": uncertain.astype(float),
            "order": _orders(value, uncertain, margin),
        },
        prior,
        bins,
    )


def decisions(d, z):
    shape = (2, 64, 2, 4, 9)
    runs = np.asarray(d["runs"])
    initial = _values(z["margins"][:, :, :, 0], (2, 64, 2, 9))
    out, prior, bins = _prior(runs, initial)
    # After allocation, score the possible execution for either checked side.
    vote = np.empty((2, 64, 2, 2, 10), dtype=np.int8)
    vote[..., :9] = np.take(_votes(z["vote"], shape), [0, 2], axis=3)
    vote[:, :, :, 0, 9] = np.sign(prior)
    for i, j in np.ndindex(64, 2):
        left, right = bins[i][j]
        result = int(runs[i, 1, 1 + j])
        vote[:, i, j, 1, 9] = np.sign(left[result] - right[result])
    return dict(out, vote=vote)


def _pair(left, right):
    # The mean of the individual probabilities and the joint probability,
    # each in quarter-points given two independent half-point scores.
    return np.stack((left + right, left * right), axis=-1)


def recount(vote, order):
    points = 1 + vote * np.array([1, -1])[:, None, None]
    totals = np.zeros((2, 16, 10, 7, 2), dtype=np.int64)
    for i, l, r in np.ndindex(64, 2, 2):
        a, b = points[:, i, l, 0], points[:, i, l, 1]
        c, d = points[:, _next(i), r, 0], points[:, _next(i), r, 1]
        left = _pair(b, c)
        right = _pair(a, d)
        block = totals[:, i // 4]
        # Start with the fair random allocation, then add the signed contrast.
        block[:, :, :5] += (left + right)[:, :, None] + order[
            :, i, l, r, :, :, None
        ] * (left - right)[:, :, None]
        block[:, :, 5] += 2 * _pair(a, c)
        block[:, :, 6] += 2 * _pair(b, d)
    # Four pairs times four versions times two allocations times four quarter-points.
    return {"groups": totals / 128, "overall": totals.sum(1) / 2048}


def verify(d, z, x, y):
    decision = decisions(d, z)
    _check({k: x[k] for k in decision}, decision)
    metrics = recount(decision["vote"], decision["order"])
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memocalc_data as src
    import rtm_repair_memocalcvalue_policy as p

    sources = (7822, 7825, 7831, 7832)
    paths = (
        src.file(7822, "data"),
        src.file(7825, "policy"),
        p.file(7831, "policy"),
        p.file(7832, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7833,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Partition possible probe outputs without observing the actual reply. Compare exact minority reductions, then enumerate independent version pairs and alternative one-probe allocations.",
    }
    if save:
        p.io.save(p.file(7833, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
