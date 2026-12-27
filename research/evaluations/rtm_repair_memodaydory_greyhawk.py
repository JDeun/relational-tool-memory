"""Finite reversible sessions, including immutable utterances."""

import json
from itertools import product


def answers(c, u, a, b, p, n):
    now = a ^ ((a ^ b) & p)
    return (c, u, now, u ^ (c * ((1 << n) - 1)), u ^ now)


def experiment(n, tied, shared):
    count = 1 << n
    mask = count - 1
    phases = (0, mask) if shared else range(count)
    codes = {}
    reverse = {}
    snapshots = set()
    outside = set()
    for c, a, b in product(range(2), range(count), range(count)):
        for u, p in product([a] if tied else range(count), phases):
            q = answers(c, u, a, b, p, n)
            key = (q, answers(c, u, a, b, 0, n), answers(c, u, a, b, mask, n))
            snapshots.add(q)
            # phase bits on identical positions cannot be queried
            saved = p & (a ^ b)
            code = (c, None if tied else u, a, b, saved)
            assert (
                codes.setdefault(key, code) == code
                and reverse.setdefault(code, key) == key
            )
            if p == 0:
                outside.add(key)
            rebuilt = a if code[1] is None else code[1]
            for action in phases:
                assert answers(c, rebuilt, a, b, action, n) == answers(
                    c, u, a, b, action, n
                )
            assert answers(c, rebuilt, a, b, saved, n) == q
    size = len(codes)
    factor = 2 * (1 if tied else count)
    expected = factor * (2 * count**2 - count if shared else 6**n)
    assert size == expected and len(outside) == factor * count**2
    return {
        "n": n,
        "tied": tied,
        "shared": shared,
        "states": size,
        "bits": (size - 1).bit_length(),
        "external": len(outside),
        "snapshot": len(snapshots),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [experiment(*k) for k in product((1, 2, 3), (False, True), (False, True))],
            sort_keys=True,
        )
    )
