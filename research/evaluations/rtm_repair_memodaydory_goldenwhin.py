"""Test whether a gate answers a withheld question indirectly."""

import json
from collections import defaultdict
from itertools import combinations

from rtm_repair_memodaydory_verdigrisjay import atoms, encode, forms


def task(n, s):
    x = (1 << (n - s)) - 1
    hold = (x, x ^ 1, x ^ 2)
    z = x + 1 if s else 0
    keys = atoms(n)
    scan = encode(keys, [k for k in keys if k not in hold])
    question = encode(keys, hold)
    gate = encode(keys, [t | z for t in hold]) if z else {}
    groups = defaultdict(list)
    for a, b in forms(keys):
        y = scan[a] ^ scan[b]
        h = question[a] ^ question[b]
        label = 2 * ((h ^ (h >> 1)) & 1) + ((h ^ (h >> 2)) & 1)
        reading = (gate.get(a, 0) if a.bit_count() == n - s else 0) ^ (
            gate.get(b, 0) if b.bit_count() == n - s else 0
        )
        groups[y].append(((a, b), h, label, reading))
    return groups


def case(n, s):
    groups = task(n, s)
    left = [0] * 8
    pairs = 0
    leak = 0
    witness = None
    for items in groups.values():
        for a, b in combinations(items, 2):
            pairs += 1
            diff = a[3] ^ b[3]
            if s:
                assert diff == a[1] ^ b[1]
                leak += 1
            if a[2] == b[2]:
                continue
            for mask in range(8):
                left[mask] += int(not (mask & diff))
            if witness is None:
                witness = [a, b]
    possible = [i.bit_count() for i, v in enumerate(left) if not v]
    return {
        "n": n,
        "s": s,
        "different": left[0],
        "sham": left[0],
        "remaining": left,
        "minimum": min(possible, default=None),
        "pairs": pairs,
        "indirect": leak,
        "witness": witness,
    }


def study():
    return [case(n, s) for n in range(5, 9) for s in range(3)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
