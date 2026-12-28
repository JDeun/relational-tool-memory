"""When does deadline weighting preserve the sign of a one-probe comparison?"""

import json
from fractions import Fraction as Q
from itertools import product

P = (Q(1, 4), Q(1, 2), Q(1))


def law(a, b, qa, qb, same=False):
    if same:
        assert qa == qb
        paths = [(1, b - a, qa)]
    else:
        paths = [(Q(1, 2), 1 - 2 * a, qa), (Q(1, 2), 2 * b - 1, qb)]
    for p, x, q in paths:
        for m in (0, 1):
            yield p * (q if m else 1 - q), m * x, m * x / (4 * q)


def means(rows):
    rows = list(rows)
    assert sum(p for p, _, _ in rows) == 1
    assert all(abs(d) <= 1 for _, _, d in rows)
    return [sum(p * r[j] for p, *r in rows) for j in (0, 1)]


def study():
    cases = 0
    for same, a, b, qa, qb in product(range(2), range(2), range(2), P, P):
        if same and qa != qb:
            continue
        assert means(law(a, b, qa, qb, same))[1] == Q(b - a, 4)
        cases += 1
    old, new = Q(4, 5), Q(7, 10)
    ex = means(law(old, new, Q(1, 4), Q(1)))
    # Resolved successes and failures when all new successes arrive, but only 1/6 of failures.
    q = new + (1 - new) / 6
    bad = (new - (1 - new) / 6) / q
    biased = (bad - (2 * old - 1)) / 8
    fixed = Q(3, 4) * Q(1, 10)
    return {
        "cases": cases,
        "example": [new - old, *ex],
        "informative": [q, biased],
        "range": [fixed - Q(1, 4), fixed + Q(1, 4)],
        "fallback": fixed,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
