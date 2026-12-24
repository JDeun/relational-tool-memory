"""Exact two-field scalar comparison, with no language labels or model inputs."""

from itertools import product

READS = ("original", "field", "whole")


def _case(a, b, t, u, v):
    """a and b are first-field tenths, t is twice alpha. All outputs use /40."""
    pairs = ((a, b, u[0], v[0]), (10 - a, 10 - b, u[1], v[1]))
    left = a * u[0] + (10 - a) * u[1]
    right = b * v[0] + (10 - b) * v[1]
    original = 2 * (left + right)
    field = sum((i + j) * (t * x + (2 - t) * y) for i, j, x, y in pairs)
    whole = 2 * (t * left + (2 - t) * right)
    delta = sum((t * (i + j) - 2 * i) * (x - y) for i, j, x, y in pairs)
    if field - original != delta or (u == v and field != original):
        raise ArithmeticError("Within-field conservation failed")

    # Each g numerator is in quarters. The two signed mass differences
    # in tenths cancel, so total variation in tenths equals abs(b-a).
    g0, g1 = (t * x - (2 - t) * y for _, _, x, y in pairs)
    gap = (b - a) * (g0 - g1)
    bound = abs(b - a) * abs(g0 - g1)
    if field - whole != gap or abs(field - whole) != bound:
        raise ArithmeticError("Two-field difference or bound equality failed")
    return {
        "original": original,
        "field": field,
        "whole": whole,
        "delta": delta,
        "gap": gap,
        "bound": bound,
    }


def _counts():
    return {
        "cases": 0,
        "positive": dict.fromkeys(READS, 0),
        "zero": dict.fromkeys(READS, 0),
        "outputChanges": dict.fromkeys(READS[1:], 0),
        "signChanges": dict.fromkeys(READS[1:], 0),
        "toPositive": dict.fromkeys(READS[1:], 0),
        "toNonpositive": dict.fromkeys(READS[1:], 0),
        "fieldOnly": 0,
        "wholeOnly": 0,
        "both": 0,
        "disagreements": 0,
        "boundEqual": 0,
    }


def _record(counts, row):
    counts["cases"] += 1
    counts["boundEqual"] += abs(row["field"] - row["whole"]) == row["bound"]
    for key in READS:
        counts["positive"][key] += row[key] > 0
        counts["zero"][key] += row[key] == 0
    base = row["original"] > 0
    for key in READS[1:]:
        counts["outputChanges"][key] += row[key] != row["original"]
        if (row[key] > 0) != base:
            counts["signChanges"][key] += 1
            counts["toNonpositive" if base else "toPositive"][key] += 1
    field, whole = row["field"] > 0, row["whole"] > 0
    counts["fieldOnly"] += field != base and whole == base
    counts["wholeOnly"] += whole != base and field == base
    counts["both"] += field != base and whole != base
    counts["disagreements"] += field != whole


def _summarize(cases):
    all_rows, same = _counts(), _counts()
    for a, b, t, u, v in cases:
        row = _case(a, b, t, u, v)
        _record(all_rows, row)
        if u == v:
            _record(same, row)
    return {"all": all_rows, "sameValues": same}


def _example(v):
    u = (1, -2)
    return {
        "aTenths": [9, 1],
        "bTenths": [1, 9],
        "alpha": 1,
        "u": list(u),
        "v": list(v),
        **_case(9, 1, 2, u, v),
    }


def grid():
    """Enumerate the registered combinations, counting only strictly positive reads."""
    masses = range(1, 10)
    pairs = tuple(product((-2, -1, 1, 2), repeat=2))
    result = _summarize(product(masses, masses, range(3), pairs, pairs))
    if result["all"]["cases"] != 62208 or result["sameValues"]["cases"] != 3888:
        raise ArithmeticError("Incomplete scalar grid")
    return {
        "readOrder": list(READS),
        "denominator": 40,
        "deltaOrder": "field - original",
        "gapOrder": "field - whole",
        **result,
        "example": _example((1, 1)),
        "converse": _example((1, -2)),
    }
