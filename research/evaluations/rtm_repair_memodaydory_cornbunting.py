"""Rank of the response to arbitrary values under a fixed prefix and one future visit."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_seaeagle as s


def rank(rows):
    base = {}
    for vector in rows:
        v = list(vector)
        for i, x in enumerate(v):
            if not x:
                continue
            if i not in base:
                base[i] = [a / x for a in v]
                break
            v[:] = [a - x * b for a, b in zip(v, base[i], strict=True)]
    return len(base)


def audit(k, n):
    tags = [t % k for t in range(n)]
    rows = []
    independent = []
    for future in [[], *[[a] for a in range(k)]]:
        w = s.stream(tags + future, Q(3, 4), Q(2, 3), k)[0]
        for j, u in enumerate(w):
            rows.append(u[:n])
            independent.append([Q(0)] * (j * n) + u[:n] + [Q(0)] * ((k - j - 1) * n))
    a, b = rank(rows), rank(independent)
    assert a <= n and a <= b <= min(n * k, k * k)
    return [k, n, a, b]


if __name__ == "__main__":
    print(json.dumps([audit(k, n) for k in range(2, 7) for n in range(1, 7)]))
