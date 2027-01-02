"""R5696. Independent population cost of a frozen stopping policy with direct votes."""

from functools import cache
from math import comb, factorial

import numpy as np

LENGTH = (1, 4, 16, 64)
SIZES = (9, 11, 12)


def _binomial(n, p):
    k = np.arange(n + 1)
    return (
        np.array([comb(n, j) for j in range(n + 1)])
        * p[..., None] ** k
        * (1 - p[..., None]) ** (n - k)
    )


@cache
def _query_loss(depth, n):
    """Cost by old hits, recent hits and number of *correct* current votes."""
    old, recent, ones = np.ogrid[:9, : 5 + depth, : n + 1]
    total = 12 + depth + n
    # Integrating q^h (1-q)^(total-h) under a uniform prior gives
    # h! (total-h)! / (total+1)!. The denominator is common to both labels.
    beta = np.array(
        [factorial(h) * factorial(total - h) for h in range(total + 1)], dtype=object
    )

    def support(correct):
        return 4 * beta[old + recent + correct] + beta[8 - old + recent + correct]

    yes, no = support(ones), support(n - ones)
    # Signal error is 3/25. Compare the expected Brier gain to both prices
    # with exact integers, including strict ties. No population rate enters.
    low, high = 3 * yes + 22 * no, 22 * yes + 3 * no
    numerator = 100 * 19**2 * (yes * no) ** 2
    denominator = (yes + no) ** 2 * low * high
    p = np.asarray(yes / (yes + no), dtype=np.float64)
    p0 = np.asarray(3 * yes / low, dtype=np.float64)
    p1 = np.asarray(22 * yes / high, dtype=np.float64)
    result = np.zeros_like(p)
    # The fair C0 cancels in C0 XOR A0 XOR A1 = Y XOR report error.
    # For Y=0 the number of ones is n minus the number of correct reports.
    for cents in (3, 16):
        inspect = numerator > cents * denominator
        loss0 = np.where(inspect, (22 * p0**2 + 3 * p1**2) / 25 + cents / 100, p**2)
        loss1 = np.where(
            inspect,
            (3 * (1 - p0) ** 2 + 22 * (1 - p1) ** 2) / 25 + cents / 100,
            (1 - p) ** 2,
        )
        result += (loss0[..., ::-1] + loss1) / 4
    result.setflags(write=False)
    return result


def reference(policy, rates):
    """Return mean cost [length, stay/reverse, q] for a fixed boolean policy.

    True opens another archived record unless all eight are already open.
    Population rates weight the outcomes of decisions made without their use.
    """
    policy, rates = np.asarray(policy), np.asarray(rates)
    if (
        policy.shape != (4, 9, 9, 13)
        or policy.dtype.kind != "b"
        or rates.ndim != 1
        or not len(rates)
        or rates.dtype.kind not in "iuf"
        or not ((rates >= 0) & (rates <= 1)).all()
    ):
        raise ValueError(
            "Expected a boolean stopping table and a vector of probabilities"
        )
    rates = rates.astype(np.float64, copy=False)
    q = rates[None, :, None, None]
    price = 0.015 / np.asarray(LENGTH)[:, None, None, None]
    votes = {n: _binomial(n, rates) for n in SIZES}
    for depth in range(8, -1, -1):
        stop = sum(
            np.einsum("ijk,qk->qij", _query_loss(depth, n), votes[n]) for n in SIZES
        ) / len(SIZES)
        if depth == 8:
            value = stop[None]
        else:
            more = price + (1 - q) * value[..., :-1] + q * value[..., 1:]
            value = np.where(policy[:, None, depth, :, : 5 + depth], more, stop[None])
    old = _binomial(8, np.stack((rates, 1 - rates)))
    return np.einsum("lqij,rqi,qj->lrq", value, old, _binomial(4, rates))
