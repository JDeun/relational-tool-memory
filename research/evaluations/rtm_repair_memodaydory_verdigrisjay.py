"""Exhaustive indistinguishability classes when three query inputs are withheld."""

import json
from collections import defaultdict
from itertools import combinations


def atoms(n):
    return [i for i in range(1 << n) if i.bit_count() >= 2]


def forms(keys):
    yield (0, 0)
    for k in keys:
        yield (0, k)
    yield from combinations(keys, 2)


def activate(a, x):
    return int(bool(a) and (x & a) == a)


def encode(keys, scan):
    return {a: sum(activate(a, x) << i for i, x in enumerate(scan)) for a in [0, *keys]}


def ceiling(n, s):
    x = (1 << (n - s)) - 1
    hold = [x, x ^ 1, x ^ 2]
    keys = atoms(n)
    code = encode(keys, [a for a in keys if a not in hold])
    query = encode(keys, hold)
    groups = defaultdict(lambda: [0, 0, 0, 0])
    example = None
    first = {}
    for a, b in forms(keys):
        y = code[a] ^ code[b]
        v = query[a] ^ query[b]
        ans = ((v ^ (v >> 1)) & 1) * 2 + ((v ^ (v >> 2)) & 1)
        groups[y][ans] += 1
        if y in first and first[y][0] != ans and example is None:
            example = [first[y], [ans, a, b]]
        first[y] = (ans, a, b)
    count = sum(map(sum, groups.values()))
    single = joint = ambiguous = 0
    for row in groups.values():
        u, v, w, t = row
        single += max(u + v, w + t) + max(u + w, v + t)
        joint += max(row)
        ambiguous += int(max(row) < sum(row))
    return {
        "n": n,
        "s": s,
        "count": count,
        "patterns": len(groups),
        "ambiguous": ambiguous,
        "single": single,
        "joint": joint,
        "example": example,
    }


def study():
    out = [ceiling(n, s) for n in range(5, 9) for s in range(n - 2)]
    assert all((a["joint"] == a["count"]) == (a["s"] >= 3) for a in out)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
