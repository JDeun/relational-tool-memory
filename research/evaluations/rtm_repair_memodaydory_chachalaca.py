"""CHACHALACA. Exhaustive finite grid for independent threshold decisions."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations_with_replacement, permutations, product

LEVELS = tuple(Q(x, 8) for x in (7, 5, 3, 1))


def pivot_index(items, needed):
    """Items are stably sorted by decreasing probability. Prefer earliest ties."""
    return items.index(items[needed - 1])


def after(items, i):
    return items[:i] + items[i + 1 :]


def cost(items, needed, i, continuation):
    rest = after(items, i)
    p = items[i]
    return 1 + p * continuation(rest, needed - 1) + (1 - p) * continuation(rest, needed)


@cache
def optimum(items, needed):
    if not 0 < needed <= len(items):
        return Q(0)
    # Equal probabilities leave the same multiset and continuation law.
    return min(
        cost(items, needed, i, optimum)
        for i in range(len(items))
        if not i or items[i] != items[i - 1]
    )


@cache
def pivot(items, needed):
    if not 0 < needed <= len(items):
        return Q(0)
    return cost(items, needed, pivot_index(items, needed), pivot)


@cache
def fixed(items, needed):
    if not 0 < needed <= len(items):
        return Q(0)
    return cost(items, needed, 0, fixed)


def best_fixed(items, needed):
    # Repeated copies of the same probability give identical fixed costs.
    return min((fixed(order, needed), order) for order in set(permutations(items)))


def check_votes(items, needed):
    """Verify the vote decision and expected number read by direct enumeration."""
    weights = tuple(int(8 * p) for p in items)
    count = 0
    for votes in product((0, 1), repeat=len(items)):
        r = needed
        left = items
        remaining = votes
        while 0 < r <= len(left):
            i = pivot_index(left, r)
            r -= remaining[i]
            left = after(left, i)
            remaining = after(remaining, i)
        assert (r == 0) == (sum(votes) >= needed)
        mass = 1
        for w, v in zip(weights, votes, strict=True):
            mass *= w if v else 8 - w
        count += mass * (len(items) - len(left))
    assert Q(count, 8 ** len(items)) == pivot(items, needed)
    return 2 ** len(items)


def study():
    rows = {}
    example = counterexample = None
    for n in range(1, 8):
        cases = matches = checked = fixed_cases = wins = 0
        for items in combinations_with_replacement(LEVELS, n):
            for k in range(1, n + 1):
                cases += 1
                best = optimum(items, k)
                rule = pivot(items, k)
                assert best <= rule
                checked += check_votes(items, k)
                record = {"p": items, "k": k, "optimal": best, "pivot": rule}
                if best == rule:
                    matches += 1
                elif counterexample is None:
                    counterexample = record
                if n <= 5:
                    fixed_cases += 1
                    bound, order = best_fixed(items, k)
                    assert best <= bound
                    gap = bound - rule
                    if gap > 0:
                        wins += 1
                        if example is None or gap > example["gain"]:
                            example = {
                                **record,
                                "fixed": bound,
                                "order": order,
                                "gain": gap,
                            }
        rows[n] = {
            "cases": cases,
            "matches": matches,
            "vote_tables": checked,
            "fixed_cases": fixed_cases,
            "strict_wins": wins,
        }
    totals = {key: sum(row[key] for row in rows.values()) for key in rows[1]}
    return {
        "rows": rows,
        "totals": totals,
        "all_optimal": totals["matches"] == totals["cases"],
        "counterexample": counterexample,
        "example": example,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
