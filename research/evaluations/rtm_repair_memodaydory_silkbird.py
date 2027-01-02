"""Optimal exact decisions for dependent reports with a possible edit."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations_with_replacement, product
from math import prod

GRID = [w[::-1] for w in combinations_with_replacement(range(1, 10), 4) if sum(w) == 12]
BITS = list(product((0, 1), repeat=4))
START = (-1,) * 4


def distribution(w, a, b):
    out = {}
    for z in BITS:
        masses = [
            w[i]
            * prod(
                (v if y else 4 - v)
                for j, y in enumerate(z)
                for v in [a if j == i else b]
            )
            for i in range(4)
        ]
        out[z] = (sum(masses), sum(m for m, y in zip(masses, z, strict=True) if y))
    assert sum(t for t, _ in out.values()) == 12 * 256
    return out


def trial(w, a, b):
    base = distribution(w, a, b)
    edit = distribution(w[-1:] + w[:-1], a, b)
    fixed = full = diff = 0
    for bits, (total, pos) in base.items():
        guess = sum(q * z for q, z in zip(w, bits, strict=True)) > 6
        fixed += pos if guess else total - pos
        full += max(pos, total - pos)
        diff += total * int(guess != (2 * pos > total))

    @cache
    def response(z):
        keys = [
            v for v in BITS if all(i < 0 or i == j for i, j in zip(z, v, strict=True))
        ]

        def decided(d):
            return len({2 * d[k][1] > d[k][0] for k in keys}) == 1

        return sum(base[k][0] for k in keys), decided(base), decided(edit)

    @cache
    def cost(z, both, greedy):
        mass, first, second = response(z)
        if first and (not both or second):
            return 0
        vals = []
        for i, u in enumerate(z):
            if u >= 0:
                continue
            vals.append(
                sum(
                    cost(z[:i] + (value,) + z[i + 1 :], both, greedy)
                    for value in (0, 1)
                )
            )
            if greedy:
                break
        return mass + min(vals)

    greedy = cost(START, False, True)
    opt = cost(START, False, False)
    keep = cost(START, True, False)
    assert full >= fixed and greedy >= opt and keep >= opt
    return dict(
        w=w,
        a=a,
        b=b,
        **{
            k: str(Q(v, 3072))
            for k, v in {
                "greedy": greedy,
                "opt": opt,
                "keep": keep,
                "change": diff,
                "fixed": fixed,
                "full": full,
            }.items()
        },
    )


def study():
    return [trial(w, a, b) for w, a, b in product(GRID, (1, 2, 3), (1, 2, 3))]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
