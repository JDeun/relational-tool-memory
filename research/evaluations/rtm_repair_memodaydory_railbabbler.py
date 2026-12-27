"""RAILBABBLER. Exact two-question decisions with a shared latent polarity."""

import json
from fractions import Fraction as F
from itertools import product


def prediction(mask, t, z):
    return 1 if mask & (1 << (int(t > 0) * 2 + int(z > 0))) else -1


def rates(mask, a, b):
    def one(g):
        return sum(
            (
                (a if t == f else 1 - a) * (b if z == g * f else 1 - b) / 2
                for f, t, z in product((-1, 1), repeat=3)
                if prediction(mask, t, z) == f
            ),
            F(0),
        )

    return one(1), one(-1)


def record(a, b, p):
    r = [rates(i, a, b) for i in range(16)]
    s = [p * x + (1 - p) * y for x, y in r]

    def j(i, h):
        return p * r[i][0] * r[h][0] + (1 - p) * r[i][1] * r[h][1]

    single = max(range(16), key=lambda i: (s[i], j(i, i)))
    pair = max(range(16), key=lambda i: (j(i, i), s[i]))
    direct = max(j(i, h) for i, h in product(range(16), repeat=2))
    assert direct == j(pair, pair)
    assert max(x * y for x, y in product(s, repeat=2)) == s[single] ** 2
    best = single
    for _ in range(16):
        nxt = max(range(16), key=lambda k, i=best: j(i, k))
        if j(best, nxt) == j(best, best):
            break
        best = nxt
    assert j(best, best) == max(j(best, i) for i in range(16))
    boundary = []
    for i in range(16):
        if not any(
            s[k] >= s[i] and j(k, k) >= j(i, i) and (s[k] > s[i] or j(k, k) > j(i, i))
            for k in range(16)
        ):
            boundary.append(i)

    def summary(i):
        return {
            "rule": i,
            "rates": list(map(str, r[i])),
            "single": str(s[i]),
            "pair": str(j(i, i)),
        }

    return {
        "single": summary(single),
        "pair": summary(pair),
        "response": summary(best),
        "independent": str(s[single] ** 2),
        "gap": str(direct - j(single, single)),
        "frontier": [summary(i) for i in boundary],
    }


def study():
    return {
        f"{a},{b}": {
            str(p): record(a, b, p)
            for p in map(F, ("1/2", "9/16", "5/8", "3/4", "7/8"))
        }
        for a, b in ((F(5, 8), F(15, 16)), (F(3, 4), F(7, 8)), (F(9, 16), F(13, 16)))
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
