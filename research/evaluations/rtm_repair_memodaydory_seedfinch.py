"""SEEDFINCH. What is learned when only disagreements are audited?"""

import json
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_cranesbill import channel


def table(p, d, q, c):
    # Relabel truth to zero. The event of equality is invariant under relabeling.
    out = {}
    for a, b, y in product(range(8), repeat=3):
        ab = channel(p, a) * (d * (a == b) + (1 - d) * channel(p, b))
        out[a, b, y] = ab * (c * (y == a) + (1 - c) * channel(q, y))
    assert sum(out.values()) == 1
    return out


def solve(tab, q, selected):
    mass = sum(v for (a, b, y), v in tab.items() if not selected or a != b)
    if mass == 0:
        return None

    def prob(fn):
        return (
            sum(
                v
                for (a, b, y), v in tab.items()
                if (not selected or a != b) and fn(a, b, y)
            )
            / mass
        )

    u = prob(lambda a, b, y: a == b)
    a = prob(lambda a, b, y: a == y)
    b = prob(lambda a, b, y: b == y)
    t = (1 - q) / 7
    raw = (a - t) / (q - t)
    c = (a - b) / (1 - u)
    h = ((a - c) / (1 - c) - t) / (q - t)
    p = 6 * h / (7 - 8 * h) if selected else h
    delta = sum(v for (i, j, y), v in tab.items() if i != j)
    d = 1 - delta / (1 - p * p - (1 - p) ** 2 / 7)
    return {
        "match": a,
        "other": b,
        "naive": raw,
        "fresh_corrected": h,
        "estimate": [p, d, c],
        "eligible": mass,
    }


def observed(p, d, q, c):
    raw = table(p, d, q, c)
    return [
        sum(raw[i ^ r, j ^ r, y ^ r] for r in range(8)) / 8
        for i, j, y in product(range(8), repeat=3)
    ]


def study():
    p, d, q = Q(5, 8), Q(1, 4), Q(13, 16)
    results = {}
    for c in [Q(0), Q(1, 4), Q(3, 4)]:
        tab = table(p, d, q, c)
        a, b = solve(tab, q, False), solve(tab, q, True)
        assert a["estimate"] == b["estimate"] == [p, d, c]
        results[str(c)] = {"random": a, "selected": b}
    equal = observed(Q(1), Q(0), q, Q(0)) == observed(p, Q(1), q, Q(11, 18))
    return {"test": results, "singular": equal}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
