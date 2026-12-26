"""SESAME. An exact three-coordinate example, independent of network weights."""

import json
from fractions import Fraction

Q5, Q6, Q7 = (1, 1, 1), (1, 1, 0), (0, 1, 1)
K6, K7 = (1, 0, 0), (0, 1, 0)
WITNESS = (2, -1, -1)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def advance(x, key):
    """Difference of two updates with the same key, value, and half decay.

    The shared value term cancels. The remaining operator
    (I - key key^T / 2) / 2 is symmetric, so it also pulls back a read.
    """
    projection = Fraction(dot(key, x), 2)
    return tuple(Fraction(v - k * projection, 2) for v, k in zip(x, key, strict=True))


def rank(rows):
    """Incremental elimination with rational pivots, no tolerance."""
    pivots = {}
    for row in rows:
        v = list(map(Fraction, row))
        for i, x in enumerate(v):
            if not x:
                continue
            if i not in pivots:
                pivots[i] = [t / x for t in v]
                break
            for j, y in enumerate(pivots[i]):
                v[j] -= x * y
    return len(pivots)


def capacity(alphabet):
    """Assume unrestricted original states and five independent extra symbols.

    Restricted support, compressible originals or regeneration from a replay
    source need a different count. Fully reversible encoding requires an
    injection of all input pairs into the available output states.
    """
    states = alphabet**24
    pairs = states * alphabet**5
    return {
        "alphabet": alphabet,
        "states": states,
        "pairs": pairs,
        "extra_bits_required": (pairs // states - 1).bit_length(),
        "fits_without_external_record": pairs <= states,
    }


def report():
    next6 = advance(Q6, K6)
    next7 = advance(Q7, K7)
    after6 = advance(next7, K6)
    constraints = {
        "5": [Q5],
        "5_then_6": [Q5, next6],
        "5_then_6_then_7": [Q5, next6, after6],
        "5_then_either": [Q5, next6, next7],
    }
    checks = {}
    for name, rows in constraints.items():
        r = rank(rows)
        checks[name] = {
            "rank": r,
            "nullity": 3 - r,
            "nullity_8_columns": 8 * (3 - r),
            "read_changes": [str(dot(row, WITNESS)) for row in rows],
        }
    return {
        "witness": WITNESS,
        "checks": checks,
        "capacity": [capacity(n) for n in (2, 256, 2**16)],
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True))
