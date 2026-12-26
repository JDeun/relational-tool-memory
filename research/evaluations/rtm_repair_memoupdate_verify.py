"""R7577. Enumerate discrepancies and check the update rule with integer masses."""

from itertools import product

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memorepeat_verify import _RATES

# Equiprobable rate pairs, two possible truths, two half-points per answer.
_UNIT = len(_RATES) * 2 * 2 * 20**14
_SHAPE = (5, 5, 3, 3)


def _audit():
    """Enumerate all 4096 patterns. Every mass is a Python integer."""
    table = np.zeros((*_SHAPE, 2, len(_RATES)), dtype=object)
    for j, (left, right) in enumerate(_RATES):
        for shift, (a, b) in enumerate(((left, right), (right, left))):
            rates = (left, right) * 4 + (a, b) * 2
            for bits in product((0, 1), repeat=12):
                weight = 1
                for x, p in zip(bits, rates, strict=True):
                    weight *= p if x else 20 - p
                counts = tuple(
                    sum(bits[i:k:2]) for i, k in ((0, 8), (1, 8), (8, 12), (9, 12))
                )
                table[(*counts, shift, j)] += weight
    if not (table.sum((0, 1, 2, 3)) == 20**12).all():
        raise ArithmeticError("Incomplete audit law")
    return table


def _plan(table):
    def choose(first, last):
        return 1 if first < last else 2 if last < first else 0

    plan = np.zeros((*_SHAPE, 5), np.int8)
    advantage = np.empty(_SHAPE)
    for counts in np.ndindex(_SHAPE):
        law = table[counts]
        # Posterior difference in twentieths. Reverse the sign in the
        # shifted case. The prior odds and the 1/20 cutoff are exact.
        mass = 3 * sum(law[0]) + sum(law[1])
        diff = sum(
            (q - p) * (3 * law[0, i] - law[1, i]) for i, (p, q) in enumerate(_RATES)
        )
        advantage[counts] = diff / (20 * mass)
        a, b, c, d = counts
        plan[counts] = (
            1 if diff >= mass else 2 if diff <= -mass else 0,
            choose(a, b),
            choose(c, d),
            choose(a + c, b + d),
            0,
        )
    return plan, advantage


def _points(paths, table, plan):
    # Integrate the audit patterns before taking any reader-dependent votes.
    marks = (plan[..., None] == np.arange(3)).reshape(-1, 15).astype(object)
    weights = np.zeros((2, 2, 2, 5, 3), dtype=object)
    for shift in range(2):
        for j, rates in enumerate(_RATES):
            p, q = rates[::-1] if shift else rates
            audit = table[..., shift, j].ravel() @ marks
            for left, right in np.ndindex(2, 2):
                mass = (p if left else 20 - p) * (q if right else 20 - q)
                weights[shift, left, right] += mass * audit.reshape(5, 3)
    if not (weights.sum((1, 2, 4)) == _UNIT // 4).all():
        raise ArithmeticError("Incomplete joint law")
    totals = np.zeros((2, 2, 32, 8, 8, 5), dtype=object)
    conflict = np.zeros_like(totals)
    for a, b in np.ndindex(2, 2):
        # Same error bits in each world. Sum the two half-point credits.
        credit = 2 + paths[..., a, b, :, :] - paths[..., 1 - a, 1 - b, :, :]
        readers = credit.swapaxes(-1, -2).astype(object)
        for shift in range(2):
            points = readers @ weights[shift, a, b].T
            totals[:, shift] += points
            if a != b:
                conflict[:, shift] += points
    conflict_unit = 4 * (weights[:, 1, 0] + weights[:, 0, 1]).sum(-1)
    if not (conflict_unit == _UNIT // 100 * 33).all():
        raise ArithmeticError("Single-error normalization changed")
    return totals, conflict


def _tail(values):
    # Absolute sums are invariant under reversal of ALL signs. Pin the
    # first sign and enumerate each subset of the remaining fifteen.
    values = tuple(map(int, values))
    cutoff = abs(sum(values))
    if not cutoff:
        return 1.0
    flips = [sum(values)]
    for x in values[1:]:
        flips += [s - 2 * x for s in flips]
    return sum(abs(s) >= cutoff for s in flips) / len(flips)


def _paired(totals):
    mix = 3 * totals[:, 0] + totals[:, 1]
    controls = np.concatenate(
        (mix[..., 0, 1:], mix[..., [1, 2, 3, 5, 6, 7], 0]), axis=-1
    )
    delta = mix[..., 0, 0, None] - controls
    langs = delta.reshape(2, 32, 2, 4, 10).sum((1, 3))
    styles = (delta[:, :16] + delta[:, 16:]).sum(2)
    raw = np.array([_tail(d) for d in styles.transpose(0, 2, 1).reshape(20, 16)])
    order = raw.argsort()
    adj = np.empty_like(raw)
    adj[order] = np.minimum(1, np.maximum.accumulate(raw[order] * np.arange(20, 0, -1)))
    adjusted = adj.reshape(2, 10)
    minimum = 4 * _UNIT * 256 // 200
    passed = (
        (adjusted <= 0.05)
        & (langs > 0).all(1)
        & (styles.sum(1) >= np.array([minimum] * 4 + [4 * minimum] * 6, dtype=object))
    )
    reversed_gain = (totals[:, 1, ..., 0, 0] - totals[:, 1, ..., 0, 1]).sum((1, 2))
    passed[:, :4] &= (reversed_gain >= _UNIT * 256 // 100)[:, None]
    return adjusted, passed


def rebuild(z):
    paths = np.asarray(z["paths"])
    groups = (np.arange(32)[:, None] + [0, 8, 16, 24, 1, 17]) % 32
    if (
        paths.shape != (2, 32, 8, 2, 2, 3, 8)
        or paths.dtype.kind != "i"
        or not np.isin(paths, (-1, 0, 1)).all()
        or not np.array_equal(z["rates"], np.asarray(_RATES) / 20)
        or not np.array_equal(z["groups"], groups)
    ):
        raise ValueError("Changed observations, rates or held-out partitions")
    table = _audit()
    plan, advantage = _plan(table)
    if "mass" in z:
        np.testing.assert_array_equal(z["mass"], table.transpose(5, 4, 0, 1, 2, 3))
    if "advantage" in z:
        _check({"advantage": z["advantage"]}, {"advantage": advantage})
    if np.asarray(z["plan"]).dtype.kind not in "iu" or not np.array_equal(
        z["plan"], plan
    ):
        raise ValueError("Unexpected posterior or count-based action")
    totals, bad = _points(paths, table, plan)
    # All 32 rotations give each test item the same multiplicity.
    mult = 32 - np.bincount(groups.ravel(), minlength=32)
    if not (mult == 26).all():
        raise ValueError("Unequal test multiplicities")

    def average(points, unit):
        scores = (points.sum(3) * mult[None, None, :, None, None].astype(object)).sum(2)
        return np.asarray(scores / (unit * 32 * 26 * 8), dtype=float)

    expected = average(totals, _UNIT)
    adjusted, passed = _paired(totals)
    return {
        "expected": expected,
        "conflict": average(bad, _UNIT // 100 * 33),
        "mixed": (3 * expected[:, 0] + expected[:, 1]) / 4,
        "adjusted": adjusted,
        "passed": passed,
    }


def verify(z, y):
    result = rebuild(z)
    _check({key: y[key] for key in result}, result)
    return result


def report():
    import rtm_repair_memoupdate_policy as p
    import rtm_repair_memoupdate_score as s

    z = p.io.load(p.DEST, p.PINS[7575])
    y = p.io.load(s.DEST, p.PINS[7576])
    return {
        "run": 7577,
        "registration": p.REG,
        "sources": [p.PINS[i] for i in (7575, 7576)],
        "layout": "Enumerate twelve audit flags, two possible truths and test errors. Check 32 rotations and twenty paired tests on sixteen styles.",
    }, verify(z, y)


if __name__ == "__main__":
    import rtm_repair_memoupdate_policy as p

    p.io.save(p.file(7577, "verify"), *report())
