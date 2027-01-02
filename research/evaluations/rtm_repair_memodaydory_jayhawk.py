"""Average exact score retention by reverse suffix occupancy."""

import json
from fractions import Fraction as Q


def costs(k, n, cap=6):
    # counts[u]: number of suffixes with u unseen sources
    # weight[u]: total number of sources seen exactly once over those suffixes
    counts = {k: 1}
    weight = {k: 0}
    scores = hybrid = deletes = raw = Q(0)
    for age in range(n):
        nxt = {}
        once = {}
        denom = k ** (age + 1)
        for u, v in counts.items():
            w = weight[u]
            scores += Q(k * v * u + w, denom)
            deletes += Q(v * u + w, denom)
            hybrid += Q(k * v * min(u, cap) + w * (u < cap), denom)
            raw += Q(k * v * (u > cap) + w * (u == cap), denom)
            if u:
                nxt[u - 1] = nxt.get(u - 1, 0) + v * u
                once[u - 1] = once.get(u - 1, 0) + (w + v) * u
            if u < k:
                nxt[u] = nxt.get(u, 0) + v * (k - u)
                once[u] = once.get(u, 0) + w * (k - u - 1)
        counts, weight = nxt, once
        assert sum(counts.values()) == denom
    assert scores - deletes == k * (k - 1) * (1 - Q(k - 1, k) ** n)
    first = min(2, n)
    return {
        "sources": k,
        "length": n,
        "mean": list(map(str, (deletes, scores, hybrid, raw))),
        "max": [
            min(2 * k, n),
            n * (k - 1) + first,
            first * min(k, cap) + (n - first) * min(k - 1, cap),
        ],
        "eager": n * k,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [costs(k, n) for k in (2, 3, 8, 32) for n in (32, 256)], sort_keys=True
        )
    )
