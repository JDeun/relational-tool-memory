"""Transport a scalar edit without replaying the whole state."""

import json
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_cedarwarbler import K, L, advance, dot

KEYS = (K, (Q(0), Q(1)), L, (L[0], -L[1]), (-L[1], L[0]))


def move(z, k, a, b):
    return tuple(a * (i - b * j * dot(k, z)) for i, j in zip(z, k, strict=True))


def study():
    prior = (Q(1, 4), Q(3, 7))
    old, base = advance(prior, K, Q(3, 4), 1, Q(1, 2))
    new, on = advance(prior, K, -Q(1, 4), 1, 1)
    amp = new[2] - old[2]
    counts = [0, 0, 0]
    for k, q, a, b, v in product(KEYS, KEYS, (0, Q(1, 2), 1), (0, Q(1, 2), 1), (-1, 1)):
        x = advance(base, k, v, a, b)[1]
        y = advance(on, k, v, a, b)[1]
        change = move(K, k, a, b)
        diff = dot(q, y) - dot(q, x)
        assert diff == dot(change, q) * amp
        assert (x == y) == (a == 0 or (b == 1 and k == K))
        counts[0 if x == y else 1 if not diff else 2] += 1
    return [amp, move(K, L, Q(1, 2), Q(1, 2))[1] * amp, counts]


if __name__ == "__main__":
    print(json.dumps(study(), default=str))
