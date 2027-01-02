"""Persistent reversal per setting versus independent pair-level reversals."""

import json
from fractions import Fraction as Q
from math import log, prod


def odds(v):
    return (9 * v + 1) / (v + 9)


def study():
    rows = []
    for counts in ((11, 0, 0), (4, 4, 3)):
        a, b, c = counts
        expected = -a * 0.8 * log(81) + (b + c) * 0.75 * log(49)
        ratios = (Q(1, 81), Q(49), Q(49))
        pairs = list(zip(ratios, counts, strict=True))
        naive = prod(v**n for v, n in pairs)
        shared = prod(odds(v**n) for v, n in pairs)
        independent = prod(odds(v) ** n for v, n in pairs)
        rows.append([round(expected, 8), naive, shared, independent])
    for n in range(-11, 12):
        assert Q(1, 9) < odds(Q(81) ** n) < 9
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), default=str))
