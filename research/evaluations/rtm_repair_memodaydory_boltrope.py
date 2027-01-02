"""BOLTROPE. Exhaustive binary masks and exact cache decisions."""

import json
from fractions import Fraction as F
from itertools import combinations, product

INTERVALS = ((F(1, 4), F(1)), (F(1, 2), F(3, 4)), (F(1, 2),), (F(0), F(1)))
COST = F(1, 3)
BUDGET = 2
ITEMS = (1, 2, 3, 4)


def skip_bounds(n, s):
    return max(0, s - n), s // 2


def revision_bounds(n, k, r):
    return max(0, r - n + k), min(r, k)


def verify_range(observed, bounds):
    lo, hi = bounds
    if observed != set(range(lo, hi + 1)):
        raise ArithmeticError("Missing endpoint, gap or out-of-range count")


def masks(n):
    """A revision mask names the new terminal rows needing execution."""
    if not 1 <= n <= 6:
        raise ValueError("Expected 1 to 6 inputs")
    all_bits = (1 << n) - 1
    pairs = range(1 << n)
    # At most one requested terminal row per input, in either mode.
    revisions = [
        (left, right, (left | right).bit_count())
        for left, right in product(pairs, repeat=2)
        if not left & right
    ]
    if len(revisions) != 3**n:
        raise ArithmeticError("Incomplete revision enumeration")
    observed = [set() for _ in range(2 * n + 1)]
    checks = 0
    for a, b in product(pairs, repeat=2):
        # Set bits in a and b stand for omitted terminal rows.
        s = a.bit_count() + b.bit_count()
        built = (all_bits ^ a) | (all_bits ^ b)
        k = n - built.bit_count()
        observed[s].add(k)
        extras = [set() for _ in range(n + 1)]
        for left, right, r in revisions:
            extra = (built | left | right).bit_count() - built.bit_count()
            if extra != ((a & b) & (left | right)).bit_count():
                raise ArithmeticError("Inconsistent prefix accounting")
            extras[r].add(extra)
            checks += 1
        # Verify every fixed initial layout, not just the union of layouts.
        for r, values in enumerate(extras):
            verify_range(values, revision_bounds(n, k, r))
    if checks != 12**n:
        raise ArithmeticError("Incomplete mask enumeration")
    for s, values in enumerate(observed):
        verify_range(values, skip_bounds(n, s))
    return {
        "initialMasks": 4**n,
        "revisionMasks": len(revisions),
        "jointMasks": checks,
        "skipIntervals": len(observed),
        "revisionIntervals": (n + 1) * 4**n,
        "skipWidthsByS": [max(v) - min(v) for v in observed],
        "sharpAndGapFree": True,
    }


def policies():
    return [a for size in range(BUDGET + 1) for a in combinations(ITEMS, size)]


def benefit(keep, probabilities):
    return sum((probabilities[i - 1] - COST for i in keep), F(0))


def corner(probabilities):
    """The oracle knows probabilities, not the realized revisions."""
    values = {a: benefit(a, probabilities) for a in policies()}
    best = max(values.values())
    independent = sum(
        sorted((max(F(0), p - COST) for p in probabilities), reverse=True)[:BUDGET],
        F(0),
    )
    if independent != best:
        raise ArithmeticError("Capacity-constrained oracle disagrees")
    return values, best


def risk():
    # The third interval is degenerate, so there are eight distinct corners.
    vertices = list(product(*INTERVALS))
    feasible = policies()
    if len(set(vertices)) != 8 or len(feasible) != 11:
        raise ArithmeticError("Missing corners or policies")
    values = {a: [] for a in feasible + [ITEMS]}
    oracle = []
    for p in vertices:
        scores, best = corner(p)
        oracle.append(best)
        scores[ITEMS] = benefit(ITEMS, p)
        for a, v in scores.items():
            values[a].append(v)

    def summarize(a):
        z = values[a]
        gaps = [v - t for v, t in zip(oracle, z, strict=True)]
        # Check convex regret independently. For each comparator, maximize
        # its gain minus ours by choosing endpoints by coefficient sign.
        worst = max(
            sum(
                ((i in b) - (i in a))
                * ((interval[-1] if i in b else interval[0]) - COST)
                for i, interval in enumerate(INTERVALS, 1)
            )
            for b in feasible
        )
        if min(z) != benefit(a, vertices[0]) or max(gaps) != worst:
            raise ArithmeticError("Risk bounds disagree")
        return {
            "keep": a,
            "feasible": a in feasible,
            "minNet": min(z),
            "maxRegret": max(gaps),
            "worstRegretAt": vertices[gaps.index(max(gaps))],
        }

    rows = [summarize(a) for a in feasible]
    floor = max(row["minNet"] for row in rows)
    ceiling = min(row["maxRegret"] for row in rows)
    robust = [row["keep"] for row in rows if row["minNet"] == floor]
    regret = [row["keep"] for row in rows if row["maxRegret"] == ceiling]
    return {
        "budget": BUDGET,
        "cost": COST,
        "intervals": [(v[0], v[-1]) for v in INTERVALS],
        "distinctVertices": len(vertices),
        "feasiblePolicies": rows,
        "maximin": {"net": floor, "policies": robust},
        "minimaxRegret": {"regret": ceiling, "policies": regret},
        "sameOptima": robust == regret,
        "sharedOptima": [a for a in robust if a in regret],
        "references": {
            "none": summarize(()),
            "firstTwo": summarize((1, 2)),
            "allOutsideBudget": summarize(ITEMS),
        },
    }


def report():
    cases = {str(n): masks(n) for n in range(1, 7)}
    return {
        "bySize": cases,
        "jointMasks": sum(v["jointMasks"] for v in cases.values()),
        "risk": risk(),
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, default=str, indent=2))
