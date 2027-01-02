"""R9113. Retain the exact probe set for every completion while minimizing waits."""

from functools import cache
from itertools import combinations

import numpy as np
import rtm_repair_memodaywaitproof_paths as data


def optimize(log, weights, cap):
    if (
        log.shape != (len(weights), 8, 2)
        or not 1 <= cap <= 8
        or not (weights > 0).all()
    ):
        raise ValueError("Invalid transcript or capacity")
    n = len(weights)
    mass = list(map(int, weights))
    rows = [dict(map(tuple, row.tolist())) for row in log]
    if not all(len(r) == 8 for r in rows):
        raise ValueError("Need eight distinct observed sites")
    order = np.empty((n, 8), int)
    rounds = np.empty_like(order)
    if cap == 1:
        order[:] = log[:, :, 0]
        rounds[:] = np.arange(1, 9)
        return order, rounds, 8 * sum(mass)
    choices = {}

    @cache
    def visit(indices, seen):
        if len(seen) == 8:
            if len(indices) != 1:
                raise ValueError("Paths not distinguishable")
            return 0
        allowed = set(rows[indices[0]]).difference(seen)
        for i in indices[1:]:
            allowed.intersection_update(rows[i])
        if not allowed:
            raise ValueError("No safe next query")
        fee = sum(mass[i] for i in indices)
        # Extra guaranteed sites never increase the round count: one can save
        # the early response and ignore it until the original scheduled time.
        width = min(cap, len(allowed))
        if len(allowed) + len(seen) == 8:
            # All remaining sites are known. Every subset of this size ties.
            batches = [tuple(sorted(allowed)[:width])]
        else:
            batches = combinations(sorted(allowed), width)
        best = None
        for sites in batches:
            children = {}
            for i in indices:
                key = tuple(rows[i][site] for site in sites)
                children.setdefault(key, []).append(i)
            nxt = seen.union(sites)
            parts = [tuple(child) for child in children.values()]
            total = fee + sum(visit(part, nxt) for part in parts)
            if best is None or total < best:
                best = total
                choices[indices, seen] = (sites, parts)
        return best

    def emit(indices, seen, stage):
        if len(seen) == 8:
            return
        sites, parts = choices[indices, seen]
        pos = slice(len(seen), len(seen) + len(sites))
        order[list(indices), pos] = sites
        rounds[list(indices), pos] = stage
        for part in parts:
            emit(part, seen.union(sites), stage + 1)

    root = tuple(range(n)), frozenset()
    cost = visit(*root)
    emit(*root, 1)
    visit.cache_clear()
    return order, rounds, cost


def schedule(raw):
    order = np.empty((3, 5, 256, 8), np.int16)
    rounds = np.empty_like(order)
    cost = np.empty((3, 5), np.int64)
    for a, c in np.ndindex(3, 5):
        order[a, c], rounds[a, c], cost[a, c] = optimize(
            raw["log"][a], raw["weights"][a, 0], data.CAPS[c]
        )
    total = raw["weights"] @ rounds[..., -1].swapaxes(-1, -2)
    np.testing.assert_array_equal(total[:, 0], cost)
    expected = total / raw["denominator"]
    return {
        "order": order,
        "round": rounds,
        "total": total,
        "expected": expected,
        "twice": np.asarray((rounds[2, 3, :, -1] == 2).all()),
        "longer": np.asarray(expected[0, 0, 3] > 2),
        "half": np.asarray(expected[0, 0, 2] >= 6),
    }


def report():
    return {
        "run": 9113,
        "registration": data.REG,
        "sources": [data.PINS[9112]],
        "layout": "Policy, cap (1,2,4,7,8), path, chronological requests. Expected waits by policy, rate and cap. Optimize at 25% and retain the same schedule at the remaining rates. Flags for two waits, longer than two and seven-plus-one halving adaptive waits at cap four.",
    }, schedule(data.read(9112))


if __name__ == "__main__":
    data.io.save(data.file(9113, "schedule"), *report())
