"""Mis-specified stopping and intervention policies scored on the true mixture."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_snowprion as s


def witness(law, n=8):
    out = []
    for k in range(1, n):
        seen = {}
        pair = None
        for x, v in law.items():
            if len(x) != n:
                continue
            gap = s.t.hit(v, (1,)) - s.t.hit(v, (0,))
            if not gap:
                continue
            if x[:k] in seen and (gap > 0) != seen[x[:k]][1]:
                pair = [seen[x[:k]][0], x]
                break
            seen[x[:k]] = (x, gap > 0)
        out.append(pair)
    return out


def study():
    rs = Q(1, 50), Q(1, 5)
    truth = s.law(rs)
    _, optimal = s.policy(truth)
    _, avg = s.policy(truth, s.law((sum(rs) / 2,)))
    a, b = [s.policy(s.law((r,)))[1] for r in rs]
    known = [
        [(j + k) / 2 for j, k in zip(x, y, strict=True)]
        for x, y in zip(a, b, strict=True)
    ]
    for c, u, v, w in zip(s.COSTS, known, optimal, avg, strict=True):
        assert u[0] - c * u[1] >= v[0] - c * v[1] >= w[0] - c * w[1]
    return {
        "examples": witness(truth),
        "known": s.encode(known),
        "mix": s.encode(optimal),
        "avg": s.encode(avg),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
