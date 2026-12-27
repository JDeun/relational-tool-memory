"""Worst-case coverage for novel requests with at most one unreliable reply."""

import json
from functools import cache
from itertools import combinations, combinations_with_replacement

import rtm_repair_memodaydory_fieldlark as f

IDS = range(4)


def update(state, i, reply):
    return tuple(
        (row, k + int(row[i] != reply)) for row, k in state if not k or row[i] == reply
    )


def coverage(state):
    return sum(len({r[i] for r, _ in state}) == 1 for i in IDS)


@cache
def value(state, n):
    if n == 0 or len(state) == 1:
        return coverage(state)
    best = 0
    for i in IDS:
        if all(r[i] == state[0][0][i] for r, _ in state):
            continue
        cases = [update(state, i, z) for z in f.BITS]
        best = max(best, min(value(t, n - 1) for t in cases if t))
        if best == 4:
            return 4
    return best


def fixed(options):
    # Correct one substituted reply iff all encoded answers differ at least three times.
    diff = {
        tuple(int(u != v) for u, v in zip(a, b, strict=True))
        for a, b in combinations(options, 2)
    }
    for n in range(13):
        for q in combinations_with_replacement(IDS, n):
            if all(sum(t[i] for i in q) >= 3 for t in diff):
                return n, q
    raise AssertionError


def trial(k):
    rows = f.families(k)[(0, 0, 0, 0)]
    s = tuple((r, 0) for r in rows)
    hits = [value(s, n) for n in range(10)]
    return {
        "degree": k,
        "coverage": hits,
        "adaptive": hits.index(4),
        "fixed": fixed(rows),
    }


if __name__ == "__main__":
    print(json.dumps([trial(k) for k in (1, 2, 3)], sort_keys=True))
