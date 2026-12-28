"""Exact threshold on the influence of events before the last one."""

import json
from fractions import Fraction as Q

RATES = (5, 8, 9, 10, 12.5)


def bound(r, e):
    a = (1 - e) / e

    def prior(s):
        return (r + (1 - r) * s) / (1 - r + r * s)

    assert a * prior(a * a) - a * a == a * (a - 1) * (a + 1) ** 2 * (
        e * (1 - e) - r
    ) / (1 - r + r * a * a)
    can = r < e * (1 - e)
    s = Q(1)
    n = 0
    while can and prior(s) <= a:
        s = a * prior(s)
        n += 1
    if not can:
        assert a * prior(a * a) <= a * a
    return {
        "overrule": can,
        "ones": n if can else None,
        "arbitrary": r < e,
        "tie": r == e,
        "odds": str(prior(s) / a) if can else None,
    }


def study():
    return [bound(Q(k) / 100, Q(1, 10)) for k in RATES]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
