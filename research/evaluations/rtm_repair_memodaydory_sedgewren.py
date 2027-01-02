"""Exact independent sample size for learning a shared parity direction."""

import json
from fractions import Fraction as Q
from math import comb


def error(n, p):
    a, b = p.numerator, p.denominator
    return Q(
        sum(
            (1 if 2 * k == n else 2) * comb(n, k) * a**k * (b - a) ** (n - k)
            for k in range(n // 2 + 1)
        ),
        2 * b**n,
    )


def study():
    def values(p):
        x = [error(k, p) for k in range(1, 102)]

        def first(e):
            return next((i + 1 for i, s in enumerate(x) if s <= e), None)

        return {
            "samples": [first(Q(1, 20)), first(Q(1, 100))],
            "values": [[str(e), str(Q(3, 4) - e / 2)] for e in x],
            "copy": [str(1 - p), str(Q(1, 4) + p / 2)],
        }

    return {
        name: values(p) for name, p in {"clean": Q(3, 4), "noisy": Q(7, 10)}.items()
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
