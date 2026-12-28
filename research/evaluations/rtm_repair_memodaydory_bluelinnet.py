"""Minimax extra probes conditional on all singleton observations."""

import json
from collections import defaultdict
from functools import cache
from itertools import combinations

import rtm_repair_memodaydory_shorerobin as s


def cover(masks, goal, width):
    for group in combinations(masks, width):
        v = 0
        for j in group:
            v |= j
        if v == goal:
            return [masks[j] for j in group]
    return None


def tree(candidates, masks):
    @cache
    def solve(group):
        if group.bit_count() <= 1:
            return 0
        bound = (group.bit_count() - 1).bit_length()
        best = group.bit_count() - 1
        for mask in masks:
            a = group & mask
            if not a or a == group:
                continue
            best = min(best, 1 + max(solve(a), solve(group ^ a)))
            if best == bound:
                break
        return best

    return solve(candidates)


def best(n):
    pairs = list(combinations(range(n), 2))
    buckets = defaultdict(set)
    for h in s.hypotheses(n):
        key = tuple(s.f(h, x) for x in s.initial(n))
        j = pairs.index(h[:2])
        assert j not in buckets[key]
        buckets[key].add(j)
    rivals = sorted(
        {
            tuple(sorted((a, b)))
            for ids in buckets.values()
            for a, b in combinations(ids, 2)
        }
    )
    assert len(rivals) == len(pairs) * (len(pairs) - 1) // 2
    masks = {}
    for x in range(1 << n):
        mask = sum((s.bit(x, i) & s.bit(x, j)) << t for t, (i, j) in enumerate(pairs))
        if mask:
            masks[mask] = x
    includes = {}
    for mask, x in masks.items():
        coverbits = sum(
            (s.bit(mask, a) ^ s.bit(mask, b)) << t for t, (a, b) in enumerate(rivals)
        )
        if coverbits:
            includes[coverbits] = x
    fixed = list(s.panel(n)[n + 1 :])
    for width in range((len(pairs) - 1).bit_length(), n - 1):
        result = cover(includes, (1 << len(rivals)) - 1, width)
        if result is not None:
            fixed = result
            break
    sizes = {sum(1 << j for j in v) for v in buckets.values()}
    return {
        "n": n,
        "fixed": fixed,
        "adaptive": max(tree(g, masks) for g in sizes),
        "largest": max(map(len, buckets.values())),
        "rivals": len(rivals),
    }


if __name__ == "__main__":
    print(json.dumps([best(n) for n in (4, 5, 6)], sort_keys=True))
