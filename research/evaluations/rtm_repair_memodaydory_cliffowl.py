"""Exact expected gain of a limited third challenge, including cases left alone."""

import json
from collections import defaultdict
from math import comb

from rtm_repair_memodaydory_fogmartin import A, B, Q, distribution, marginal


def cap(n, k, p):
    return sum(min(k, i) * comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1))


def allocate(gains, n, k, reverse):
    delta = total = p = Q(0)
    for gain, prob in sorted(gains.items(), reverse=reverse):
        p += prob
        cur = cap(n, k, p)
        total += (cur - delta) * gain
        delta = cur
    assert delta == k and p == 1
    return Q(1, 2) + total / n


def study():
    a, b = (distribution(*s) for s in (A, B))
    weight = marginal(a, 2)
    assert weight == marginal(b, 2)
    gains = defaultdict(Q)
    for key, prob in weight.items():
        p, q = [marginal(s, 3)[(*key, 1)] / prob for s in (a, b)]
        gains[abs(p - q) / 2] += prob
    rows = []
    for k in (1, 3, 6, 12):
        best = allocate(gains, 12, k, True)
        worst = allocate(gains, 12, k, False)
        fixed = Q(1, 2) + sum(v * w for v, w in gains.items()) * k / 12
        assert best >= fixed >= worst
        rows.append([k, 12, 24 + k, *map(str, (best, fixed, worst))])
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
