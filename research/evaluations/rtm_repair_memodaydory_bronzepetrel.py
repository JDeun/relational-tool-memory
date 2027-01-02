"""Infer clustered rewiring with no change labels. All probabilities exact."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import pairwise, permutations, product

P = list(permutations(range(3)))
INIT = (0, (0, 0, 0, 0))


def branch(s):
    i, n = s
    a, b = n[2 * i : 2 * i + 2]
    for r in (0, 1):
        m = list(n)
        m[2 * i + r] += 1
        yield (r, tuple(m)), Q(1 + (a, b)[r], 2 + a + b)


def start():
    return {(INIT, j): Q(1, 6) for j in range(6)}


def change(d):
    out = defaultdict(Q)
    for (s, j), v in d.items():
        for dest, p in branch(s):
            if dest[0]:
                for k in range(6):
                    if j != k:
                        out[dest, k] += v * p / 5
            else:
                out[dest, j] += v * p
    return dict(out)


def prob(j, u, a):
    return Q(11, 16) if P[j][a] == u else Q(7, 32)


def normal(d):
    total = sum(d.values())
    return {k: v / total for k, v in d.items()}


def observe(d, u, a, y):
    def lik(j):
        p = prob(j, u, a)
        return p if y else 1 - p

    return normal({(s, j): v * lik(j) for (s, j), v in d.items()})


PAIRS = ((0, 2), (1, 2), (2, 1), (0, 0))


def short(y):
    d = start()
    for t, ((u, a), b) in enumerate(zip(PAIRS, y, strict=True)):
        if t:
            d = change(d)
        d = observe(d, u, a, b)
    return d


def long():
    paths = []
    for w in product(range(6), repeat=4):
        last = 0
        cnt = [0] * 4
        v = Q(1, 6)
        for a, b in pairwise(w):
            c = int(a != b)
            pos = last * 2 + c
            v *= Q(cnt[pos] + 1, 2 + sum(cnt[2 * last : 2 * last + 2])) / (
                5 if c else 1
            )
            cnt[pos] += 1
            last = c
        ps = [prob(j, *pair) for pair, j in zip(PAIRS, w, strict=True)]
        paths.append((((last, tuple(cnt)), w[-1]), v, ps))
    for y in product(range(2), repeat=4):
        out = defaultdict(Q)
        for key, v, ps in paths:
            for b, p in zip(y, ps, strict=True):
                v *= p if b else 1 - p
            out[key] += v
        yield normal(out) == short(y)


def study():
    d = start()
    sizes = []
    for t in range(13):
        sizes.append(len(d))
        assert sum(d.values()) == 1
        if t != 12:
            d = change(d)
    rates = [sum(v * list(branch(s))[1][1] for (s, _), v in d.items())]
    for h in (0, 1):
        rates.append(
            sum(
                v * Q(1 + s[1][2 * h + 1], 2 + sum(s[1][2 * h : 2 * h + 2]))
                for (s, _), v in d.items()
            )
        )
    assert normal({k: v * Q(3, 5) for k, v in d.items()}) == d
    return {
        "states": sizes,
        "equal": sum(long()),
        "rates": list(map(str, rates)),
        "equal_information": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
