"""BUSHSHRIKE. Exact correction tables for two ordinary and three routing reports."""

import json
from fractions import Fraction as Q
from itertools import combinations_with_replacement, pairwise, product

import rtm_repair_memodaydory_woodrail as w


def mean(j):
    a = 25**j * 7 ** (3 - j)
    b = 7**j * 25 ** (3 - j)
    return Q(a - b, a + b)


MEANS = tuple(mean(j) for j in range(4))
PAIRS = tuple(r.as_integer_ratio() for r in MEANS)


def changes(bits):
    return sum(x != y for x, y in pairwise(bits))


def row_code(a, b):
    """Evaluate a + r_j b with integer arithmetic. Ties are zero."""
    return "".join("1" if a * d + b * n > 0 else "0" for n, d in PAIRS)


def prototypes():
    # Each row is affine in increasing r. At most one sign change is
    # possible, even at a tie. Interior thresholds realize every such word.
    assert all(x < y for x, y in pairwise(MEANS))
    candidates = [(-1, 0), (1, 0)]
    for x, y in pairwise(MEANS):
        n, d = ((x + y) / 2).as_integer_ratio()
        candidates.extend(((-n, d), (n, -d)))
    reps = {row_code(a, b): (a, b) for a, b in candidates}
    assert set(reps) == {f"{k:04b}" for k in range(16) if changes(f"{k:04b}") <= 1}
    return reps


def inverse(rows):
    """Columns of |det(W)| W^{-1}; the common positive factor preserves signs."""
    a, b, c = rows
    cols = (w.cross(b, c), w.cross(c, a), w.cross(a, b))
    det = w.dot(a, cols[0])
    if not det:
        raise ValueError("singular matrix needs a separate feasibility test")
    sign = 1 if det > 0 else -1
    adj = tuple(tuple(sign * v for v in column) for column in cols)
    assert all(
        w.dot(row, column) == abs(det) * (i == j)
        for i, row in enumerate(rows)
        for j, column in enumerate(adj)
    )
    return det, adj


def solve(columns, target):
    return tuple(w.dot(row, target) for row in zip(*columns, strict=True))


def certify(rows, reps):
    det, cols = inverse(rows)
    realized = set()
    for word in product(reps, repeat=3):
        intercepts, slopes = zip(*(reps[key] for key in word), strict=True)
        u, v = solve(cols, intercepts), solve(cols, slopes)
        obtained = tuple(row_code(w.dot(row, u), w.dot(row, v)) for row in rows)
        assert obtained == word
        realized.add(obtained)
    count = len(realized)
    assert count == len(reps) ** 3
    return {"rank": 3, "det": det, "patterns": count, "bits": (count - 1).bit_length()}


def study():
    reps = prototypes()
    cases = []
    for kinds in combinations_with_replacement(w.ACTIONS, 2):
        for reports in product(w.SIGNS, repeat=2):
            rows = tuple(w.direction(kinds, reports, i) for i in range(3))
            check = certify(rows, reps)
            cases.append({"actions": "".join(kinds), "answers": reports, **check})
    assert len(cases) == 60
    return {
        "means": MEANS,
        "max_changes": max(map(changes, reps)),
        "row_patterns": sorted(reps),
        "rows": cases,
        "checked": sum(row["patterns"] for row in cases),
        "fixed_bits": max(row["bits"] for row in cases),
        "table_bits": 12,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
