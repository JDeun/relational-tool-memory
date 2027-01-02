"""Two fixed route mechanisms agree through two readings, including the reference."""

import json
from collections import defaultdict

from rtm_repair_memodaydory_duskplover import CELLS, Q, distribution

A = (Q(4, 5), Q(2, 5), Q(98, 109), Q(109, 140), Q(0), False)
B = (Q(2, 5), Q(4, 5), Q(1, 2), Q(3, 10), Q(1), False)
S = (Q(2, 5), Q(4, 5), Q(3, 13), Q(13, 14), Q(13, 14), False)
P = (Q(4, 5), Q(2, 5), Q(1), Q(1), Q(0), False)
OPTIONS = (A, B, S, P, S)


def marginal(law, n):
    out = defaultdict(Q)
    for k, v in zip(CELLS, law, strict=True):
        out[k[: 1 + n]] += v
    return out


def tv(p, q):
    return sum(abs(v - q[k]) for k, v in p.items()) / 2


def study():
    a, b = (distribution(*s) for s in (A, B))
    dist = [tv(marginal(a, i), marginal(b, i)) for i in range(4)]
    assert dist[:3] == [0] * 3 and dist[-1] > 0
    rows = []
    for key, w in marginal(a, 2).items():
        x, y = [marginal(law, 3)[(*key, 1)] / w for law in (a, b)]
        rows.append([key, *map(str, (w, x, y, abs(x - y) / 2))])
    assert sum(Q(r[1]) * Q(r[4]) for r in rows) == dist[3] / 2
    return {"tv": list(map(str, dist)), "gain": rows}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
