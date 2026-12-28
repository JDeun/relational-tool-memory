"""Conservative suffix certificates verifiable by exact ordered filtering."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_dawnprion as d


def full(seq, p, q):
    a, b = 1, 1
    for x in seq:
        a, b = (
            ((q - p) * a + p * b) * (1 if x else 9),
            (p * a + (q - p) * b) * (9 if x else 1),
        )
    return int(b > a), a + b


def read(seq, p, q):
    # Difference of final masses, contracted from right to left.
    a, b = -1, 1
    for i in range(1, len(seq) + 1):
        x = seq[-i]
        a *= 1 if x else 9
        b *= 9 if x else 1
        a, b = (q - p) * a + p * b, p * a + (q - p) * b
        if min(a, b) > 0 or max(a, b) <= 0:
            break
    return int(a + b > 0), i


def count(r, n=12):
    p, q = r.numerator, r.denominator
    freq = [0] * (n + 1)
    mass = [0] * (n + 1)
    flips = 0
    for seq in product((0, 1), repeat=n):
        y, w = full(seq, p, q)
        z, i = read(seq, p, q)
        assert z == y
        freq[i] += 1
        mass[i] += w
        flips += int(y != seq[-1])
    assert sum(mass) == 2 * (10 * q) ** n

    def avg(v):
        return str(Q(sum(i * x for i, x in enumerate(v)), sum(v)))

    return {"freq": freq, "mean": avg(freq), "weighted": avg(mass), "changed": flips}


def study():
    return [count(Q(k) / 100) for k in d.RATES]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
