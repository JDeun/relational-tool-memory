"""TROPICBIRD: exact first passage with one output check per independent event."""

import json
from fractions import Fraction
from math import comb

PROBABILITIES = tuple(Fraction(i, 8) for i in (2, 4, 5, 6, 7))
CAPS = (16, 64, 256)
PRICE = Fraction(3, 256)
THRESHOLD = 20


def agreement(p):
    """The report agrees with a correct proposal with probability 25/32."""
    return (25 * p + 7 * (1 - p)) * Fraction(1, 32)


def boundary(n, threshold):
    """Least number of agreements that reaches the inclusive threshold."""
    lo, hi = 0, n + 1
    while lo < hi:
        k = (lo + hi) // 2
        if 5**k * 3 ** (n - k) * threshold.denominator >= threshold.numerator * 4**n:
            hi = k
        else:
            lo = k + 1
    return lo


def first_passage(q, caps, threshold=THRESHOLD):
    """Propagate only unadopted paths, scaled by denominator(q)**n."""
    agree, base = q.numerator, q.denominator
    disagree = base - agree
    assert 0 <= agree <= base and threshold > 1
    active = [1]
    scale = 1
    stopped = spent = 0
    rows = {}
    for n in range(1, max(caps) + 1):
        # A measurement is paid for exactly when this step is reached.
        spent = (spent + sum(active)) * base
        scale *= base
        stopped *= base
        next_weights = [0] * (n + 1)
        for k, mass in enumerate(active):
            next_weights[k + 1] += mass * agree
            next_weights[k] += mass * disagree
        cutoff = boundary(n, threshold)
        new = sum(next_weights[cutoff:])
        stopped += new
        active = next_weights[:cutoff]
        assert stopped + sum(active) == scale
        if n not in caps:
            continue
        # Terminal-only paths continue even after a transient crossing.
        terminal = sum(
            comb(n, k) * agree**k * disagree ** (n - k) for k in range(cutoff, n + 1)
        )
        assert terminal <= stopped
        checks = Fraction(spent, scale)
        assert 1 <= checks <= n
        rows[str(n)] = {
            "first_hit": Fraction(stopped, scale),
            "strictly_before_cap": Fraction(stopped - new, scale),
            "first_at_cap": Fraction(new, scale),
            "terminal_only": Fraction(terminal, scale),
            "mean_checks": checks,
            "mean_cost": checks * PRICE,
            "terminal_cost": n * PRICE,
        }
    return rows


def study():
    rows = {}
    null_max = Fraction(0)
    for p in PROBABILITIES:
        q = agreement(p)
        caps = first_passage(q, CAPS)
        rows[str(p)] = caps
        for result in caps.values():
            result["agreement"] = q
            if p <= Fraction(1, 2):
                # E[next multiplier] <= 1, so the first-passage bound is 1/20.
                assert (3 + 2 * q) / 4 <= 1
                null_max = max(null_max, result["first_hit"])
    assert null_max <= Fraction(1, THRESHOLD)
    return {
        "rows": rows,
        "max_null_first_hit": null_max,
        "false_adoption_bound": Fraction(1, THRESHOLD),
        "null_passes": null_max <= Fraction(1, THRESHOLD),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
