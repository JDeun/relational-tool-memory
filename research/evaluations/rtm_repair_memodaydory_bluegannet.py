"""BLUEGANNET. Exact inverse-CDF reuse with one fixed uniform per draw."""

import json
from fractions import Fraction as Q
from itertools import product

GRID = 65536
FIXED = Q(5, 4)
WEIGHTS = ((3, 1, 2, 4), (1, 5, 1, 1), (2, 2, 2, 2))
COEFF = ((0, 1, 2, 1), (2, 0, 1, 0), (1, 1, 1, 1))


def draw(w, u):
    if not w or min(w) <= 0 or not 0 <= u < 1:
        raise ValueError("positive weights and 0 <= u < 1 required")
    threshold = u * sum(w)
    total = 0
    for i, value in enumerate(w):
        total += value
        if total > threshold:
            return i
    raise ArithmeticError("no selection")


def box(w, c, scale):
    if (
        len(w) != len(c)
        or not w
        or min(w) <= 0
        or scale < 1
        or any(not isinstance(k, int) or k < 0 for k in c)
    ):
        raise ValueError("invalid logit bounds")
    return [(Q(a) / Q(scale) ** k, a * Q(scale) ** k) for a, k in zip(w, c)]


def cuts(intervals, index):
    # Each prefix mass is nondecreasing in every included weight and
    # nonincreasing in every excluded one. Both extrema are attained.
    low, high = zip(*intervals)
    left = sum(high[:index])
    right = sum(low[: index + 1])
    before = Q(left, left + sum(low[index:]))
    through = Q(right, right + sum(high[index + 1 :]))
    return before, through


def max_safe(w, c, u):
    pick = draw(w, u)
    # The boxes are nested; the full grid may be safe.
    lo, hi = 0, GRID + 1
    while lo + 1 < hi:
        m = (lo + hi) // 2
        a, b = cuts(box(w, c, 1 + Q(m, GRID)), pick)
        if a <= u < b:
            lo = m
        else:
            hi = m
    return lo


def check(w, c, u, scale):
    pick = draw(w, u)
    a, b = cuts(box(w, c, scale), pick)
    # Independently enumerate all endpoint assignments as signed exponents.
    changed = 0
    for signs in product((-1, 1), repeat=len(w)):
        corner = tuple(a * Q(scale) ** (s * k) for a, k, s in zip(w, c, signs))
        changed += draw(corner, u) != pick
    if (a <= u < b) != (changed == 0):
        raise ArithmeticError("CDF certificate disagrees with corner enumeration")
    return changed


def report(w, c):
    uniform = (max(c),) * len(c)
    radii, changed, baseline = [], [], []
    for j in range(40):
        u = Q(j, 40)
        m = max_safe(w, c, u)
        if check(w, c, u, 1 + Q(m, GRID)):
            raise ArithmeticError("unsafe radius")
        if m < GRID and not check(w, c, u, 1 + Q(m + 1, GRID)):
            raise ArithmeticError("radius not maximal")
        radii.append(m)
        changed.append(check(w, c, u, FIXED))
        baseline.append(check(w, uniform, u, FIXED))
        if (m >= GRID * (FIXED - 1)) != (changed[-1] == 0):
            raise ArithmeticError("grid disagrees with fixed-scale check")
        if changed[-1] and not baseline[-1]:
            raise ArithmeticError("wider box certifies a failed case")
    return {
        "weights": w,
        "coefficients": c,
        "grid_max_m": radii,
        "at_grid_limit": radii.count(GRID),
        "next_grid_failures": len(radii) - radii.count(GRID),
        "changed_corners": changed,
        "uniform_changed_corners": baseline,
        "certified": changed.count(0),
        "uniform_certified": baseline.count(0),
    }


def evaluate():
    u = Q(7, 10)
    pair = ((3, 1), (2, 1))
    rows = [report(w, c) for w, c in product(WEIGHTS, COEFF)]
    return {
        "example": {
            "u": str(u),
            "weights": pair,
            "greedy": [w.index(max(w)) for w in pair],
            "sampled": [draw(w, u) for w in pair],
        },
        "grid_denominator": GRID,
        "fixed_scale": str(FIXED),
        "uniforms": "j/40 in j order, 0 through 39",
        "scope": "Independent logit intervals. Corner counts include repeated endpoints.",
        "rows": rows,
        "totals": {
            key: sum(r[key] for r in rows)
            for key in (
                "certified",
                "uniform_certified",
                "at_grid_limit",
                "next_grid_failures",
            )
        },
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, separators=(",", ":")))
