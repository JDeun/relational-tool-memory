"""WOODPEWEE. Exact laws for repeated reports and an independent instrument."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

SIGNS = (-1, 1)
WORLD_A = (Q(3, 4), Q(0))
WORLD_B = (Q(1, 2), Q(1, 14))


def report(x, c):
    return Q(2 + x * c, 4)


def conditional(outcome, c, copy, separate=False):
    """Marginalize a single copy flag for the whole first instrument."""
    same = outcome[:-1] if separate else outcome
    independent = prod(report(x, c) for x in same)
    copied = report(same[0], c) if all(x == same[0] for x in same) else Q(0)
    probability = (1 - copy) * independent + copy * copied
    # The second instrument shares C but never the first instrument's error.
    if separate:
        probability *= report(outcome[-1], c)
    return probability


def law(size, active, copy, separate=False):
    """Keep ordered sign strings, including all outcomes of a separate last probe."""
    assert size >= 1 + int(separate)
    prior = {1: active / 2, -1: active / 2, 0: 1 - active}
    result = {}
    for outcome in product(SIGNS, repeat=size):
        name = "".join("+" if x == 1 else "-" for x in outcome)
        result[name] = sum(
            p * conditional(outcome, c, copy, separate) for c, p in prior.items()
        )
    assert sum(result.values()) == 1
    return result


def compare(a, b):
    assert a.keys() == b.keys()
    tv = sum(abs(a[key] - b[key]) for key in a) / 2
    optimal = sum(max(a[key], b[key]) for key in a) / 2
    assert optimal == (1 + tv) / 2
    return {
        "A": a,
        "B": b,
        "tv": tv,
        "optimal": optimal,
        "indistinguishable": a == b,
    }


def design(size, separate=False):
    return compare(law(size, *WORLD_A, separate), law(size, *WORLD_B, separate))


def study():
    same = {n: design(n) for n in range(1, 5)}
    separate = {n: design(n, True) for n in (2, 3)}
    return {
        "same": same,
        "separate": separate,
        "same_three_identical": same[3]["indistinguishable"],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
