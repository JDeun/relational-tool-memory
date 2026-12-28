"""Third signed moment resolves a two-challenge fixed-route counterexample."""

import json
from itertools import product

from rtm_repair_memodaydory_tawnytern import MEANS, Q, root

ENV = MEANS + ((Q(1, 3), Q(2, 3)), (Q(2, 3), Q(1, 3)))
WEIGHT = (Q(0), Q(1, 4), Q(1, 2), Q(1))
MID = (Q(0), Q(1, 3), Q(2, 3), Q(1))
POST = (Q(0), Q(1, 3), Q(1, 2), Q(1))


def grid():
    return product(ENV, WEIGHT, MID, POST)


def law(env, w, d, g):
    a, b = env
    return [
        (
            w * d**j * (a if j % 2 else 1) + (1 - w) * g**j,
            w * d**j * b * (1 if j % 2 else a) + (1 - w) * g**j * a * b,
        )
        for j in range(4)
    ]


def solve(m):
    (_, mu), (x, y), (z, _), (t, u) = m
    if y == mu * x:
        return None
    d2 = (u - mu * t) / (y - mu * x)
    d = root(d2)
    if z == d2:
        b = (y - mu * d) / (d - x)
        a = mu / b
        w = (1 - x / d) / (1 - a)
    else:
        g = (t - d2 * x) / (z - d2)
        w = (z - g * g) / (d2 - g * g)
        a = (x - (1 - w) * g) / (w * d)
        b = mu / a
    return a, b, w, d


def study():
    held = good = 0
    for env, w, d, g in grid():
        s = solve(law(env, w, d, g))
        if not w * d:
            assert s is None
            held += 1
        else:
            assert s == (*env, w, d)
            good += 1
    a = law(ENV[0], Q(243, 247), Q(247, 486), Q(0))
    b = law(ENV[1], Q(1, 4), Q(7, 9), Q(10, 27))
    assert a[:3] == b[:3] and a[3] != b[3]
    return {"good": good, "held": held, "third": [list(map(str, v[3])) for v in (a, b)]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
