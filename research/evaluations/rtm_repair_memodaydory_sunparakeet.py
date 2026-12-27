"""Accuracy-optimal and ordinary-safe adaptive decisions."""

import json
from collections import Counter
from functools import cache

import rtm_repair_memodaydory_junglecrow as j


@cache
def decide(ids, values, budget, safe):
    options = []
    for y in (0, 1):
        if safe and 0 in ids and values[0] != y:
            continue
        options.append((sum(values[i] != y for i in ids), 0, -1, y))
    if budget:
        for pos, (a, b) in j.split(ids):
            left = decide(a, values, budget - 1, safe)
            right = decide(b, values, budget - 1, safe)
            options.append((left[0] + right[0], len(ids) + left[1] + right[1], pos, -1))
    return min(options)


def execute(i, mask, v, budget, safe):
    ids = j.visible(i, mask)
    calls = 0
    while True:
        _, _, pos, y = decide(ids, v, budget - calls, safe)
        if pos < 0:
            return y, calls
        ids = tuple(k for k in ids if j.CODES[k][pos] == j.CODES[i][pos])
        calls += 1


def experiment(budget, safe):
    stats = Counter()
    for mask in j.MASKS:
        for c, u, b in j.MASKS:
            mass = j.probability(mask) / 8
            v = j.task(c, u, b)
            for i in j.ALL:
                y, k = execute(i, mask, v, budget, safe)
                stats["hit"] += mass * (y == v[i]) / 5
                stats["calls"] += mass * k / 5
                stats["role" + str(i)] += mass * (y == v[i])
            ordinary = execute(0, mask, v, budget, safe)[0]
            for label, swapped in (
                ("speech", (c, 1 - u, b)),
                ("belief", (c, u, 1 - b)),
            ):
                stats[label] += mass * (
                    ordinary != execute(0, mask, j.task(*swapped), budget, safe)[0]
                )
    assert not safe or stats["role0"] == 1
    assert budget < 3 or stats["hit"] == 1
    return {k: str(a) for k, a in stats.items()}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                mode: [experiment(n, mode == "safe") for n in range(4)]
                for mode in ("average", "safe")
            },
            sort_keys=True,
        )
    )
