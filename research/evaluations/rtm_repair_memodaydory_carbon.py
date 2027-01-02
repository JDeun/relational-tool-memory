"""CARBON. Estimate control reversal from disjoint historical channel audits."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb

SIZES = (0, 1, 4, 16)
DELTAS = tuple(Q(i, 4) for i in range(5))
NOISE = Q(1, 8)


def disagreement(delta):
    """Reported signs disagree iff the reversal and noise parity differ."""
    if not 0 <= delta <= 1:
        raise ValueError("invalid reversal probability")
    odd = 2 * NOISE * (1 - NOISE)
    # odd=7/32. A reversal changes the disagreement chance from odd to 1-odd.
    return odd + Q(delta) * (1 - 2 * odd)


def enumerate_pair(delta):
    """Marginalize the shared W and the two independent reporting errors."""
    total = Q()
    for w, flip, first, second in product((0, 1), repeat=4):
        direction = 1 - w
        if (direction ^ first) != (direction ^ flip ^ second):
            total += (
                (delta if flip else 1 - delta)
                * (NOISE if first else 1 - NOISE)
                * (NOISE if second else 1 - NOISE)
                / 2
            )
    return total


def mass(n, k, delta):
    if n < 0 or not 0 <= k <= n:
        raise ValueError("invalid disagreement counts")
    p = disagreement(delta)
    return comb(n, k) * p**k * (1 - p) ** (n - k)


@cache
def posterior(n, k):
    """The common prior weight cancels for the five equally likely deltas."""
    weights = [mass(n, k, delta) for delta in DELTAS]
    return sum(d * w for d, w in zip(DELTAS, weights, strict=True)) / sum(weights)


def errors(n, delta):
    totals = dict.fromkeys(("independent", "copied", "once", "reversed"), Q())
    weights = [mass(n, k, delta) for k in range(n + 1)]
    if sum(weights) != 1:
        raise ArithmeticError("invalid binomial law")
    for k, weight in enumerate(weights):
        estimate = posterior(n, k)
        totals["independent"] += weight * (estimate - delta) ** 2
        totals["reversed"] += weight * (estimate - (1 - delta)) ** 2
    # For n=0 there is no first pair to observe or replicate.
    seen = min(1, n)
    for bit in range(seen + 1):
        weight = mass(seen, bit, delta)
        totals["copied"] += weight * (posterior(n, n * bit) - delta) ** 2
        totals["once"] += weight * (posterior(seen, bit) - delta) ** 2
    return totals


def study():
    rates = [disagreement(d) for d in DELTAS]
    if rates != [enumerate_pair(d) for d in DELTAS]:
        raise ArithmeticError("audit law")
    rows = []
    for n in SIZES:
        cases = [errors(n, d) for d in DELTAS]
        means = {
            mode: sum(row[mode] for row in cases) / len(cases) for mode in cases[0]
        }
        estimates = [posterior(n, k) for k in range(n + 1)]
        if any(x + y != 1 for x, y in zip(estimates, reversed(estimates), strict=True)):
            raise ArithmeticError("reversal symmetry")
        rows.append({"n": n, "posterior": estimates, "by_delta": cases, "mse": means})
    return {"deltas": DELTAS, "disagreement": rates, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, allow_nan=False))
