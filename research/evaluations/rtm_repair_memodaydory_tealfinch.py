"""Pair likelihoods from per-atom signatures, with exact diagonal subtraction."""

import json
from collections import defaultdict
from itertools import combinations

from rtm_repair_memodaydory_verdigrisjay import activate, atoms, encode

FACTORS = (1, 3, 7)


def labels(keys, t):
    x, y, z = t
    return {
        k: 2 * (activate(k, x) ^ activate(k, y)) + (activate(k, x) ^ activate(k, z))
        for k in keys
    }


def weights(keys, n, h):
    return {k: h ** (k.bit_count() - 2) * 5 ** (n - k.bit_count()) for k in keys}


def group(keys, scan, query, test, w):
    bins = defaultdict(int)
    square = 0
    for a in keys:
        bins[(scan[a] << 3) | query[a] | (activate(a, test) << 2)] += w[a]
        square += w[a] ** 2
    return dict(bins), square


def contract(grouped, y):
    table, square = grouped
    one = [table.get((y << 3) | i, 0) for i in range(8)]
    two = [0] * 8
    for j, weight in table.items():
        other = j ^ (y << 3)
        for i in range(8):
            two[i] += weight * table.get(other ^ i, 0)
    if not y:
        two[0] -= square
    assert all(a >= 0 and a % 2 == 0 for a in two)
    return one, two


def brute(keys, scan, query, test, w, y):
    one, two = [0] * 8, [0] * 8
    ix = {k: query[k] | (activate(k, test) << 2) for k in keys}
    for k in keys:
        if scan[k] == y:
            one[ix[k]] += w[k]
    for j, k in combinations(keys, 2):
        if scan[k] ^ scan[j] == y:
            two[ix[k] ^ ix[j]] += 2 * w[j] * w[k]
    return one, two


def study():
    keys = atoms(4)
    obs = keys[:3]
    scan = encode(keys, obs)
    total = zero = 0
    for i, j in combinations(range(4), 2):
        t = (15, 15 ^ (1 << i), 15 ^ (1 << j))
        assert not set(obs) & set(t)
        query = labels(keys, t)
        for a in set(keys) - set(obs) - set(t):
            for h in FACTORS:
                w = weights(keys, 4, h)
                bins = group(keys, scan, query, a, w)
                for y in range(8):
                    now = contract(bins, y)
                    assert now == brute(keys, scan, query, a, w, y)
                    total += 1
                    zero += int(not any(now[0] + now[1]))
    return {"checked": total, "impossible": zero}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
