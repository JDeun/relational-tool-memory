"""Bilinear rank and when the other history can safely be skipped."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_songheron as m


def rank(rows):
    basis = {}
    for r in rows:
        v = list(map(Q, r))
        for j, p in basis.items():
            if v[j]:
                v = [x - v[j] * y for x, y in zip(v, p, strict=True)]
        idx = next((j for j, x in enumerate(v) if x), None)
        if idx is not None:
            basis[idx] = [x / v[idx] for x in v]
    return len(basis)


def study():
    factors = [m.terms(t) for t in m.LOGS]
    table = []
    count = [0] * 3
    mass = [0] * 3
    lo = [min(v) for v in zip(*(x for _, x in factors), strict=True)]
    hi = [max(v) for v in zip(*(x for _, x in factors), strict=True)]
    for i, (d, x) in enumerate(factors):
        row = [m.dot(d, y) for _, y in factors]
        table.append(row)
        simple = min(d) >= 0 or max(d) < 0
        lower = sum(v * (lo[j] if v >= 0 else hi[j]) for j, v in enumerate(d))
        upper = sum(v * (hi[j] if v >= 0 else lo[j]) for j, v in enumerate(d))
        bound = lower >= 0 or upper < 0
        exact = min(row) >= 0 or max(row) < 0
        assert simple <= bound <= exact
        z = sum(m.row(m.LOGS[i], v)[1] for v in m.LOGS)
        for k, ok in enumerate((simple, bound, exact)):
            count[k] += int(ok)
            mass[k] += z * ok
    return {"rank": rank(table), "count": count, "mass": [Q(x, m.DEN) for x in mass]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
