"""Identify a fixed but mixed tap using a second independent challenge on each device."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt

MEANS = ((Q(3, 4), Q(1, 2)), (Q(1, 2), Q(3, 4)))
SIG = (-1, 1)
WEIGHTS = (Q(0), Q(1, 4), Q(7, 17), Q(1, 2), Q(1))
GAINS = (Q(1), Q(17, 18), Q(3, 5))


def response(v, m):
    return (1 + v * m) / 2


def law(world, w, d, g=None, mode="fixed"):
    a, b = MEANS[world]
    if g is None:
        g = d
    out = {k: Q(0) for k in product(SIG, repeat=3)}
    for f in SIG:
        for z, u, v in out:
            p = response(f, a) * response(z, f * b)
            if mode == "fresh":
                m = w * f * d + (1 - w) * g
                mass = response(u, m) * response(v, m)
            else:

                def prob(m, u=u, v=v):
                    return response(u, m) * (
                        int(u == v) if mode == "copy" else response(v, m)
                    )

                mass = w * prob(f * d) + (1 - w) * prob(g)
            out[z, u, v] += p * mass
    assert sum(out.values()) == 1
    return out


def moments(p):
    def expect(fun):
        return sum(v * fun(*k) for k, v in p.items())

    return [
        expect(fun)
        for fun in (
            lambda z, u, v: z,
            lambda z, u, v: u,
            lambda z, u, v: z * u,
            lambda z, u, v: u * v,
            lambda z, u, v: z * u * v,
        )
    ]


def root(x):
    t = Q(isqrt(x.numerator), isqrt(x.denominator))
    assert t * t == x
    return t


def solve(p):
    mu, x, y, c, t = moments(p)
    d = root(c)
    if not d or x == d or t != mu * c:
        return None
    b = (y - mu * d) / (d - x)
    if not b:
        return None
    a = mu / b
    if a == 1:
        return None
    return a, b, (1 - x / d) / (1 - a), d


def study():
    out = []
    for i, w, d in product(range(2), WEIGHTS, GAINS):
        p = law(i, w, d)
        sol = solve(p)
        assert sol == ((*MEANS[i], w, d) if w else None)
        out.append(
            {
                "true": [i, str(w), str(d)],
                "estimate": list(map(str, sol)) if sol else None,
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
