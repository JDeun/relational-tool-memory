"""Reversible corrections to matched observations, including copied packets."""

import json
from itertools import product
from math import prod

from rtm_repair_memodaydory_piedpuffin import Q, S, likelihood

M = likelihood([(0, True), (0, False)], True)


def packets(bits):
    return tuple((j, *bits[2 * j : 2 * j + 2]) for j in range(3))


def revise(x, k):
    return tuple((i, v, -b if i == k else b) for i, v, b in x)


def read(records):
    byid = {}
    for i, v, b in records:
        if i in byid and byid[i] != (v, b):
            raise ValueError("conflicting copy")
        byid[i] = (v, b)
    a, b = [prod(M[p][j] for p in byid.values()) for j in (0, 1)]
    return Q(a, a + b), 1 if a >= b else -1


def study():
    changes = checks = 0
    example = None
    for raw in product(S, repeat=6):
        x = packets(raw)
        other = packets(raw[::-1])
        original = read(x)
        past = (x, original[1], len(raw))
        assert read(x + (x[0],)) == original
        for j in range(3):
            y = revise(x, j)
            z = revise(y, j)
            restored = revise(z, j)
            assert (
                z == x
                and y == restored
                and read(z) == original
                and read(y) == read(restored)
            )
            assert past == (packets(raw), read(x)[1], 6)

            def query(ledger, key):
                return read(ledger[key])

            before = {"main": x, "other": other}
            update = dict(before, other=revise(other, j))
            assert query(before, "main") == query(update, "main") == original
            assert query(before, "other") == query(dict(before, main=y), "other")
            changes += int(original[1] != read(y)[1])
            checks += 1
            if j == 0 and raw == (1, 1, 1, 1, 1, -1):
                example = {
                    "past": past,
                    "states": [read(q) for q in (x, y, z, restored)],
                }
    return {"changes": changes, "checks": checks, "example": example}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
