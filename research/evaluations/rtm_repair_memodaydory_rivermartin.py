"""Independent joint-mass recursion with any previous partially observed incident."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_foresttern as a


def design(p, prior):
    @cache
    def likelihood(t, record):
        return sum(a.prob(p, t, *x) * product_prob(x, record) for x in a.BITS)

    def product_prob(x, record):
        v = 1
        for k, y in record:
            v *= a.sensor(k, y, x[k])
        return v

    @cache
    def terminal(hist):
        m = []
        for i, t in enumerate(a.T):
            v = a.bit(i, prior)
            for j in {row[0] for row in hist}:
                v *= likelihood(t, tuple((k, y) for q, k, y in hist if j == q))
            m.append(v)
        return max(
            sum(z * a.prob(p, t, u, v) for z, t in zip(m, a.T, strict=True))
            for u, v in a.BITS
        )

    def options(used, mode):
        n = 1 + max((j for j, _ in used), default=-1)
        pairs = [(j, k) for j in range(n) for k in range(2) if (j, k) not in used]
        fresh = [(n, 0), (n, 1)]
        if mode == "fresh":
            return fresh
        if mode == "paired" and pairs:
            return pairs
        return pairs + fresh

    @cache
    def best(hist, n, mode):
        if n == 0:
            return terminal(hist)
        pos = tuple((i, j) for i, j, _ in hist)
        return max(
            sum(best(hist + ((u, v, i),), n - 1, mode) for i in (0, 1))
            for u, v in options(pos, mode)
        )

    def fixed(pos, n):
        if n == 0:
            return sum(
                terminal(tuple((*k, y) for k, y in zip(pos, s, strict=True)))
                for s in product(range(2), repeat=len(pos))
            )
        return max(fixed(pos + (k,), n - 1) for k in options(pos, "all"))

    def score(n):
        opt, fresh, pair = [best((), n, mode) for mode in ("all", "fresh", "paired")]
        blind = fixed((), n)
        assert opt >= max(blind, fresh, pair)
        return opt, blind, fresh, pair

    return [score(n) for n in (1, 2, 3)]


def study():
    out = []
    for j, k in product((2, 4, 6, 8), (1, 2, 3)):
        p, h = Q(j, 10), Q(k, 4)
        x = design(p, h)
        if p == a.P and h == Q(1, 2):
            ref = a.study()
            assert x[1][0] == max(v[2] for v in ref.values())
            assert x[1][1] == max(
                v[2] for tag, v in ref.items() if tag.split("/")[1] == tag.split("/")[2]
            )
        out.append([p, h, x])
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
