"""Cost-based recheck policies with independent early and recent history rates."""

from fractions import Fraction
from itertools import product
from math import comb

import numpy as np


def _probabilities(x):
    p = np.asarray(x, dtype=np.float64)
    if not p.size or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Expected nonempty finite error probabilities in [0, 1]")
    return p


def _law(n, p):
    # Work from the supplied decimal rates. Every possible audit count is
    # represented by an integer with the same denominator for this source.
    t = Fraction(str(p))
    bad = t.numerator
    good = t.denominator - bad
    return [comb(n, k) * bad**k * good ** (n - k) for k in range(n + 1)]


def _histories(pairs, m, n):
    return np.array(
        [[a * b for a, b in product(_law(m, p), _law(n, q))] for p, q in pairs],
        dtype=object,
    )


def _forecasts():
    # Four early observations carry the same weight as one recent
    # observation under the decay rule. Both prior pseudocounts remain.
    rows = []
    for early, recent in product(range(9), range(5)):
        decay = Fraction(4 + early + 4 * recent, 32)
        short = Fraction(1 + recent, 6)
        pooled = Fraction(1 + early + recent, 14)
        rows.append((decay, short, pooled, (short + pooled) / 2))
    return rows


def _tickets(cost, forecast):
    # With positive costs the better call leaves the lower-error original
    # in the earlier slot. The other slot holds the newly checked record.
    ratio = Fraction(str(cost[0])) / Fraction(str(cost[1]))
    rows = np.zeros((169, 45, 4, 3), dtype=np.int8)
    for index, (i, j) in enumerate(product(range(13), repeat=2)):
        threshold = (1 + j + ratio * max(0, i - j)) / 14
        ask = np.array([[p < threshold for p in row] for row in forecast])
        rows[index, :, :, 0] = 2 * (~ask)
        rows[index, :, :, 1] = ask * ((i > j) + (i >= j))
        rows[index, :, :, 2] = ask * ((j > i) + (j >= i))
    return rows.reshape(169, -1)


def schedule(cost, rates, old, current):
    """Integrate recheck decisions over independent audit count histories.

    Cost holds the positive losses of earlier and later errors, in that
    order. Each row of rates gives both original source error probabilities.
    old and current pair the early eight and latest four recheck rates.
    No current answer or error rate is available to the decision maker.

    Return action[M,L,4,3,2] for decay, recent, pooled and mean. The last
    axes select the retained pair (unchanged, replace first, replace last)
    and whether its presentation order is reversed. forecast[9,5,4] uses
    early and recent error counts. Only final probabilities are rounded.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.shape != (2,) or not np.isfinite(cost).all() or not 0 < cost[0] <= cost[1]:
        raise ValueError("Expected two costs with 0 < earlier <= later")
    rates, old, current = map(_probabilities, (rates, old, current))
    if (
        rates.ndim != 2
        or rates.shape[1] != 2
        or old.ndim != 1
        or current.shape != old.shape
    ):
        raise ValueError("Expected M pairs of rates and matching length-L vectors")

    forecast = _forecasts()
    decisions = _tickets(cost, forecast)
    original = _histories(rates, 12, 12)
    recheck = _histories(zip(old, current, strict=True), 8, 4)
    # Integrate over original counts, then over both periods of the
    # recheck source. Each row has two tickets to split call ties exactly.
    retained = (original @ decisions).reshape(len(rates), 45, 12)
    totals = (recheck @ retained).reshape(len(rates), len(old), 4, 3)
    mass = 2 * original.sum(1)[:, None] * recheck.sum(1)[None, :]
    if not np.all(totals.sum(-1) == mass[..., None]):
        raise ArithmeticError("Incomplete audit probability mass")
    action = np.zeros((len(rates), len(old), 4, 3, 2), dtype=np.float64)
    action[..., [0, 1, 2], [0, 1, 0]] = np.asarray(
        totals / mass[..., None, None], dtype=np.float64
    )
    return {
        "action": action,
        "forecast": np.asarray(forecast, dtype=np.float64).reshape(9, 5, 4),
    }
