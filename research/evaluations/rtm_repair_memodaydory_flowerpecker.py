"""FLOWERPECKER: exact table capacity with common-sign slope coordinates."""

import json
from fractions import Fraction
from itertools import combinations_with_replacement, pairwise, product
from math import lcm

import rtm_repair_memodaydory_woodrail as w


def mean(j):
    a = 25**j * 7 ** (3 - j)
    b = 7**j * 25 ** (3 - j)
    return Fraction(a - b, a + b)


MEANS = tuple(mean(j) for j in range(4))
assert all(a < b for a, b in pairwise(MEANS))
CUTS = (-1, *((a + b) / 2 for a, b in pairwise(MEANS)), 1)
SCALE = lcm(*(x.denominator for x in (*MEANS, *CUTS)))
R = tuple(int(x * SCALE) for x in MEANS)
THRESHOLDS = tuple(int(x * SCALE) for x in CUTS)


def witness(rows, thresholds, sign):
    """Choose v constant, invert W to place independent thresholds for u."""
    a, b, c = rows
    dual = (w.cross(b, c), w.cross(c, a), w.cross(a, b))
    det = w.dot(a, dual[0])
    assert det != 0
    orientation = 1 if det > 0 else -1
    rhs = tuple(-sign * t * sum(row) for row, t in zip(rows, thresholds, strict=True))
    u = tuple(orientation * w.dot(column, rhs) for column in zip(*dual, strict=True))
    v = (sign * abs(det) * SCALE,) * 3
    return u, v


def verify(rows, sign):
    """Every positive row has the chosen slope sign, so only monotone bits occur."""
    assert all(min(row) > 0 for row in rows)
    tables = set()
    for thresholds in product(THRESHOLDS, repeat=3):
        u, v = witness(rows, thresholds, sign)
        assert all(sign * x > 0 for x in v)
        table = []
        for row, t in zip(rows, thresholds, strict=True):
            intercept, slope = w.dot(row, u), w.dot(row, v)
            scores = tuple(SCALE * intercept + r * slope for r in R)
            assert all(scores)
            bits = tuple(x > 0 for x in scores)
            assert bits == tuple(sign * (r - t) > 0 for r in R)
            table.append(bits)
        tables.add(tuple(table))
    assert len(tables) == (len(R) + 1) ** 3
    return tables


def capacity(rows):
    increasing = verify(rows, 1)
    decreasing = verify(rows, -1)
    common = increasing & decreasing
    assert all(all(len(set(row)) == 1 for row in table) for table in common)
    assert len(common) == 2**3
    known = len(increasing)
    unknown = len(increasing | decreasing)
    return {
        "known_patterns": known,
        "known_bits": (known - 1).bit_length(),
        "constant_patterns": len(common),
        "unknown_patterns": unknown,
        "unknown_bits": (unknown - 1).bit_length(),
    }


def study():
    rows = []
    for extra in combinations_with_replacement(w.ACTIONS, 2):
        actions = "".join(extra)
        for answers in product(w.SIGNS, repeat=2):
            vectors = tuple(w.direction(actions, answers, i) for i in range(3))
            result = capacity(vectors)
            rows.append({"actions": actions, "answers": answers, **result})
    assert len(rows) == 60
    assert all(all(r[k] == value for k, value in result.items()) for r in rows)
    return {"rows": rows, **result, "table_bits": 12, "upper_bound_for_direct": True}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
