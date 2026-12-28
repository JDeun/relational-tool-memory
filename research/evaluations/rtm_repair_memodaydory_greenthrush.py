"""Compare rational replacement, withdrawal and reapplication with a full rebuild."""

import json
from fractions import Fraction as Q
from functools import cache
from math import prod

import rtm_repair_memodaydory_alpineprion as a


def update(h, v, x, y):
    out = list(v)
    out[0] *= Q(2 * h[y] + 1, 2 * h[x] - 1)
    for j, c in enumerate(a.terms(h)):
        b, t = a.SIGN[x][j], a.SIGN[y][j]
        if b != t:
            out[j + 1] *= Q(2 * c[t] + 1, 2 * c[b] - 1)
    return tuple(out)


@cache
def view(h, v):
    n = sum(h)
    cnt = a.terms(h)
    weights = [prod(v[i + 1] for i in group) / len(a.BASIS) for group in a.BASIS]
    denom = v[0] + sum(weights)
    p = []
    for x, t in enumerate(h):
        marg = [Q(2 * c[s] + 1, 2 * n + 2) for s, c in zip(a.SIGN[x], cnt, strict=True)]
        mass = v[0] * Q(2 * t + 1, 2 * n + 8) + sum(
            w * prod(marg[j] for j in b) for w, b in zip(weights, a.BASIS, strict=True)
        )
        p.append(mass / denom)
    assert sum(p) == 1
    return v[0] / denom, tuple(p), tuple(p[j + 1] > p[j] for j in range(0, 8, 2))


def study():
    out = []
    for n in range(1, 5):
        rows = switches = flips = 0
        for h in a.counts(n):
            v = a.bank(h)
            start = view(h, v)
            for x in range(8):
                if h[x]:
                    for y in range(8):
                        if x == y:
                            continue
                        k = a.change(h, x, y)
                        p = update(h, v, x, y)
                        undo = update(k, p, y, x)
                        again = update(h, undo, x, y)
                        assert again == p == a.bank(k) and undo == v
                        end = view(k, p)
                        assert view(h, undo) == start and view(k, again) == end == view(
                            k, a.bank(k)
                        )
                        rows += 1
                        switches += (start[0] - Q(1, 2)) * (end[0] - Q(1, 2)) < 0
                        flips += start[2] != end[2]
        out.append([rows, switches, flips])
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
