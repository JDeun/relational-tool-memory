"""An all-zero record can conceal any one of eight independent conjunctions."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations


def traces():
    keys = [(1 << i) | (1 << j) for i, j in list(combinations(range(5), 2))[:8]]
    truth = [[int(h != 0 and h & x == h) for x in keys] for h in (0, *keys)]
    assert all(
        not any(v ^ (int(i == k)) for i, v in enumerate(row, 1))
        for k, row in enumerate(truth)
    )
    return truth


def branches(w, i, noise):
    a, b = noise
    for yes in (True, False):
        yield tuple(t * (b - a if (j == i) == yes else a) for j, t in enumerate(w))


@cache
def reward(size, k, copy):
    if not k or size <= 1 or copy:
        return 0, int(size > 0)
    # The no-discrepancy branch retains one fewer candidate, including the clean one.
    a, b = reward(size - 1, k - 1, copy)
    return a + 1, b + 1


def study():
    t = traces()
    out = []
    for k in range(9):
        row = {}
        for dup in (False, True):
            found = forced = 0
            for world, record in enumerate(t):
                seen = [0] * k if dup else record[:k]
                answer = seen.index(1) + 1 if any(seen) else 0
                forced += int(answer == world)
                found += int(answer == world != 0)
            assert (found, forced) == reward(9, k, dup)
            row["copy" if dup else "fresh"] = [str(Q(found, 9)), str(Q(forced, 9))]
        out.append(row)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
