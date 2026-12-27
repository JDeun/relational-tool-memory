"""ROCKPIPIT. Audit an easy question only if it teaches enough about later ones."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

SIG = (-1, 1)
GRID = [Q(v, 8) for v in (5, 6, 7, 8)]


def prob(x, p):
    return p if x == 1 else 1 - p


@cache
def learned(q, r, copy):
    # All current observations are aligned to H. Verify the free law separately.
    simple = {}
    for s in SIG:
        for h in SIG:
            simple[s, h] = sum(
                prob(n, q) / 2 for n, g in product(SIG, repeat=2) if g * s * n == h
            )
    assert set(simple.values()) == {Q(1, 2)}
    now = later = Q(0)
    for z in SIG:
        current = {x: Q(0) for x in SIG}
        future = current.copy()
        for s, n, u in product(SIG, repeat=3):
            e = s * n
            mass = (
                prob(n, q) * prob(u, r) / 2 * ((1 - copy) * (z == e) + copy * (z == -1))
            )
            current[e] += mass
            future[s * u] += mass
        now += max(current.values())
        later += max(future.values())
    return now, later


def rows(q, r, n):
    scores = {}
    for i in range(n + 1):
        for key, c in (("address", Q(0)), ("direction", Q(1, 2))):
            current, future = learned(q if not i else r, r, c)
            score = Q(max(i - 1, 0), 2) + (current if i else 0) + (n - i) * future
            scores[i, key] = score
    # Before the single intervention every free observation has the same law.
    waiting = Q(0)
    for remaining in range(1, n + 1):
        waiting = max(
            [waiting + Q(1, 2)]
            + [
                a + (remaining - 1) * b
                for a, b in (learned(r, r, c) for c in (Q(0), Q(1, 2)))
            ]
        )
    assert waiting == max(t for (i, _), t in scores.items() if i)
    assert all(scores[i, "address"] >= scores[i, "direction"] for i in range(n + 1))
    early = scores[0, "address"]
    assert early == n * (q * r + (1 - q) * (1 - r))
    assert waiting == 1 + (n - 1) * (r * r + (1 - r) ** 2)
    return {
        "early": str(early),
        "wait": str(waiting),
        "direction": str(scores[0, "direction"]),
        "gap": str(early - waiting),
    }


def study():
    out = {}
    for q, r in product(GRID, repeat=2):
        tab = [rows(q, r, n) for n in range(1, 13)]
        out[f"{q},{r}"] = {
            "first": next((i + 1 for i, t in enumerate(tab) if Q(t["gap"]) > 0), None),
            "rows": tab,
        }
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
