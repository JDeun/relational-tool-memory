"""Minimax query depth and nonadaptive separating response sets."""

import json
from itertools import combinations, product

import rtm_repair_memodaydory_orangewing as o
from rtm_repair_memodaydory_orangewing import j


def test(p, q):
    return j.task(*q[1])[p[q[0]]]


QUERIES = tuple(product(j.ALL, j.MASKS))


def tree(candidates):
    if len(candidates) <= 1:
        return 0, len(candidates)

    def split(q):
        return abs(2 * sum(test(p, q) for p in candidates) - len(candidates))

    q = min(QUERIES, key=split)
    assert split(q) < len(candidates)
    a, b = [tree([p for p in candidates if test(p, q) == z]) for z in range(2)]
    return max(a[0], b[0]) + 1, a[1] + b[1]


def lower(candidates):
    if len(candidates) < 2:
        return 0
    m = min(
        max(n, len(candidates) - n)
        for n in [sum(test(p, q) for p in candidates) for q in QUERIES]
    )
    return 1 + (m - 1).bit_length()


def fixed():
    # If the same two rules remain indistinguishable in two slots they can be swapped.
    sets = {}
    for k in range(4):
        for query in combinations(j.MASKS, k):
            missing = frozenset(
                (a, b)
                for a, b in combinations(j.ALL, 2)
                if all(j.task(*s)[a] == j.task(*s)[b] for s in query)
            )
            sets.setdefault(missing, query)
    ordered = sorted(sets, key=lambda m: len(sets[m]))

    def search(rem, start, budget, seen, plan):
        if not rem:
            keys = {tuple(test(p, q) for q in plan) for p in o.PERMS}
            return plan if len(keys) == 120 else None
        for k in range(start, len(ordered)):
            m = ordered[k]
            q = sets[m]
            if rem * len(q) > budget:
                break
            if seen & m:
                continue
            new = plan + [(5 - rem, s) for s in q]
            res = search(rem - 1, k, budget - len(q), seen | m, new)
            if res is not None:
                return res
        return None

    for budget in range(7, 16):
        result = search(5, 0, budget, set(), [])
        if result is not None:
            assert len(result) == budget
            return result
    raise AssertionError


def experiment():
    stable = o.partition([s for s in j.MASKS if s[1] == s[2]])
    assert all(len(g) == 2 for g in stable)
    plan = fixed()
    assert all(tree(g) == (1, 2) for g in stable)
    return {
        "before": tree(o.PERMS),
        "lower": lower(o.PERMS),
        "stable": len(stable),
        "after": 1,
        "nonadaptive": len(plan),
        "example": plan,
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True))
