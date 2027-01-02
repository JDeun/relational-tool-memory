"""R7574. Exact independent checks of audit signs and held-out source reliability."""

from itertools import product

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofrozen_verify import _tail
from rtm_repair_memorepeat_verify import _RATES

# Two equiprobable worlds, two half-points, eight audit and two test flags.
_UNIT = 2 * 2 * len(_RATES) * 20**10


def _audit(first, last):
    """Enumerate every pattern of eight discrepancies, without observing counts at test."""
    weights = np.zeros(3, dtype=np.int64)
    for flags in product((0, 1), repeat=8):
        count = 1
        for bit, rate in zip(flags, (first, last) * 4, strict=True):
            count *= rate if bit else 20 - rate
        left, right = sum(flags[::2]), sum(flags[1::2])
        sign = 0 if left == right else 1 if left < right else 2
        weights[sign] += count
    if weights.sum() != 20**8:
        raise ArithmeticError("Audit mass mismatch")
    return weights


def _points(paths):
    # The conditional audit law is shared by all folds. Only the evaluation
    # error rates change when the two sources exchange reliability.
    weights = np.zeros((2, 2, 2, 3), dtype=np.int64)
    for p, q in _RATES:
        audit = _audit(p, q)
        for shift, (first, last) in enumerate(((p, q), (q, p))):
            for a, b in np.ndindex(2, 2):
                weight = (first if a else 20 - first) * (last if b else 20 - last)
                weights[shift, a, b] += weight * audit
    if not (weights.sum(axis=(1, 2, 3)) == _UNIT // 4).all():
        raise ArithmeticError("Test mass mismatch")
    conflict = np.zeros((2, 2, 32, 8, 8), dtype=np.int64)
    totals = np.zeros_like(conflict)
    for truth, left_bad, right_bad in np.ndindex(2, 2, 2):
        votes = paths[:, :, :, truth ^ left_bad, truth ^ right_bad]
        credit = np.where(votes == 0, 1, 2 * (votes == 1 - 2 * truth))
        amount = np.einsum("migrk,sr->msigk", credit, weights[:, left_bad, right_bad])
        totals += amount
        if left_bad != right_bad:
            conflict += amount
    conflict_unit = 4 * int((weights[0, 0, 1] + weights[0, 1, 0]).sum())
    if conflict_unit != _UNIT // 100 * 33:
        raise ArithmeticError("Incorrect single-error normalization")
    return totals, conflict, conflict_unit


def _held_out(points, groups, unit):
    expected_groups = np.arange(8)[:, None] + 8 * np.arange(4)
    if not np.array_equal(groups, expected_groups):
        raise ValueError("Changed calibration or held-out partition")
    values = np.empty((2, 2, 8, 8), dtype=np.int64)
    for j, group in enumerate(groups):
        keep = np.ones(32, dtype=bool)
        keep[group] = False
        values[:, :, j] = points[:, :, keep].sum(axis=(2, 3))
    # Each item contributes to seven of the eight folds. Do not count
    # these appearances as independent samples for the hypothesis test.
    if not np.array_equal(values.sum(axis=2), 7 * points.sum(axis=(2, 3))):
        raise ArithmeticError("Unequal test multiplicities")
    return values.sum(axis=2) / (unit * 28 * 8 * 8)


def _paired(points):
    delta = points[..., :1] - points[..., 1:]
    by_language = delta.reshape(2, 32, 2, 4, 7).sum((1, 3))
    by_style = (delta[:, :16] + delta[:, 16:]).sum(axis=2)
    p = np.array([_tail(d) for d in by_style.transpose(0, 2, 1).reshape(14, 16)])
    corrected = np.empty_like(p)
    order = p.argsort()
    corrected[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(14, 0, -1))
    )
    adjusted = corrected.reshape(2, 7)
    # Scale the denominator down instead of multiplying large signed totals.
    threshold = (_UNIT * 256 // 100) * np.array([2, 2, 2, 1, 2, 2, 2])
    passed = (
        (adjusted <= 0.05)
        & (by_language > 0).all(axis=1)
        & (by_style.sum(axis=1) >= threshold)
    )
    return adjusted, passed


def rebuild(z):
    paths = np.asarray(z["paths"])
    if (
        paths.shape != (2, 32, 8, 2, 2, 3, 8)
        or paths.dtype.kind != "i"
        or not np.isin(paths, (-1, 0, 1)).all()
        or not np.array_equal(z["rates"], np.asarray(_RATES) / 20)
    ):
        raise ValueError("Unexpected signed choices or error probabilities")
    totals, one_bad, unit = _points(paths)
    expected = _held_out(totals, z["groups"], _UNIT)
    conflict = _held_out(one_bad, z["groups"], unit)
    adjusted, passed = _paired(totals[:, 0])
    return {
        "expected": expected,
        "conflict": conflict,
        "adjusted": adjusted,
        "passed": passed,
        "gain": expected[..., 0] - expected[..., 4],
    }


def verify(z, y):
    result = rebuild(z)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memoaudit_policy as p
    import rtm_repair_memoaudit_score as s

    z = p.io.load(p.DEST, p.PINS[7572])
    y = p.io.load(s.DEST, p.PINS[7573])
    return {
        "run": 7574,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7572, 7573)],
        "layout": "Enumerate audit flags, integrate the two possible test reliabilities and verify eight held-out folds and 14 paired style tests.",
    }, verify(z, y)


if __name__ == "__main__":
    import rtm_repair_memoaudit_policy as p

    p.io.save(p.file(7574, "verify"), *report())
