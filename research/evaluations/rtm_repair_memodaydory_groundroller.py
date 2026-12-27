"""GROUNDROLLER. Exact first-crossing risks for repeated checks of a single event."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb, gcd

EVENTS = 64
REPEATS = (1, 2, 4)
TARGET = 20
ALPHA = Q(1, 20)


def law(m):
    """One fair latent truth per event; each report is independently noisy given truth."""
    denominator = 2 * 32**m
    words = {}
    for signs in product((-1, 1), repeat=m):
        k = signs.count(1)
        words[signs] = 25**k * 7 ** (m - k) + 7**k * 25 ** (m - k)
    assert sum(words.values()) == denominator
    assert 2 * sum(w for x, w in words.items() if x[0] == 1) == denominator
    return words, denominator


def first_only(n, target):
    """Fair, independent first reports. Stop on the first hit, including equality."""
    live = {0: 1}
    for i in range(1, n + 1):
        after = {}
        for wins, mass in live.items():
            for k in (wins, wins + 1):
                if 5**k * 3 ** (i - k) < target * 4**i:
                    after[k] = after.get(k, 0) + mass
        live = after
    return 1 - Q(sum(live.values()), 2**n)


def naive(n, m, target):
    words, denominator = law(m)
    # Keep the maximum within each word on the same denominator as its endpoint.
    # This catches a threshold crossing even if a later report reverses it.
    patterns = Counter()
    scale = 4**m
    for signs, weight in words.items():
        num = scale
        peak = 0
        for sign in signs:
            num = (num // 4) * (4 + sign)
            peak = max(peak, num)
        patterns[num, peak] += weight
    live = {1: 1}
    barrier = target
    for _ in range(n):
        barrier *= scale
        after = {}
        for num, mass in live.items():
            for (endpoint, peak), weight in patterns.items():
                if num * peak < barrier:
                    key = num * endpoint
                    after[key] = after.get(key, 0) + mass * weight
        live = after
    return 1 - Q(sum(live.values()), denominator**n)


def averaged(n, m, target):
    """Integrate neutral events combinatorially instead of rounding log wealth."""
    words, denominator = law(m)
    scale = 4 * m
    steps = Counter()
    for signs, weight in words.items():
        steps[scale + sum(signs)] += weight
    assert sum(k * v for k, v in steps.items()) == scale * denominator
    # A unit multiplier cannot cross the threshold or alter subsequent wealth.
    # If k nonneutral events occur, their ordering alone determines survival.
    neutral = steps.pop(scale, 0)
    # Reduce common powers of two to keep integer keys short.
    d = gcd(scale, *steps)
    scale //= d
    active = [(num // d, w) for num, w in steps.items()]
    live = {1: 1}
    barrier = target
    survival = neutral**n
    for k in range(1, n + 1):
        barrier *= scale
        after = {}
        for num, mass in live.items():
            for step, weight in active:
                key = num * step
                if key < barrier:
                    after[key] = after.get(key, 0) + mass * weight
        live = after
        survival += comb(n, k) * neutral ** (n - k) * sum(live.values())
    return 1 - Q(survival, denominator**n)


def study():
    first = first_only(EVENTS, TARGET)
    rows = {}
    for m in REPEATS:
        values = {
            "naive": naive(EVENTS, m, TARGET),
            "first": first,
            "averaged": averaged(EVENTS, m, TARGET),
        }
        if m == 1:
            assert len(set(values.values())) == 1
        assert all(0 <= v <= 1 for v in values.values())
        assert values["first"] <= ALPHA and values["averaged"] <= ALPHA
        rows[str(m)] = {
            **values,
            "over_five_percent": {k: v > ALPHA for k, v in values.items()},
        }
    return {"events": EVENTS, "threshold": TARGET, "first": first, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
