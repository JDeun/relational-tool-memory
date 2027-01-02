"""Finite action trees with a shared but unknown sign, and fixed-cost controls."""

import json
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product

STATE = tuple(product("XYU", (-1, 1)))
INIT = (1,) * 6


def split(w, op):
    def update(outcome):
        return tuple(
            p * (25 + outcome * s * (15 if op == "P" else 12 * (op == k)))
            for p, (k, s) in zip(w, STATE, strict=True)
        )

    left, right = update(-1), update(1)
    assert sum(left) + sum(right) == 50 * sum(w)
    return left, right


def best(w):
    return max(sum(w[i : i + 2]) for i in (0, 2, 4))


def end(w, k):
    if k == "cause":
        return Q(best(w))
    return Q(9, 20) * (sum(w) + Q(3, 5) * abs(sum(w[1::2]) - sum(w[::2])))


def fixed(w, seq, k):
    if not seq:
        return end(w, k)
    return sum(fixed(row, seq[1:], k) for row in split(w, seq[0])) / 50


@lru_cache(None)
def search(w, arms, n, k):
    if n == 0:
        return end(w, k), ""
    cand = [
        (sum(search(row, arms, n - 1, k)[0] for row in split(w, a)) / 50, a)
        for a in arms
    ]
    return max(cand, key=lambda t: t[0])


def study():
    out = {}
    for k in ("cause", "pair"):
        table = {
            "".join(seq): fixed(INIT, seq, k) / 6 for seq in product("PXY", repeat=4)
        }
        out[k] = {}
        for arms in ("P", "X", "XY", "PX", "PXY"):
            val, first = search(INIT, arms, 4, k)
            rows = {p: v for p, v in table.items() if set(p) <= set(arms)}
            peak = max(rows.values())
            assert val / 6 >= peak
            out[k][arms] = {
                "fixed": peak,
                "adaptive": val / 6,
                "first": first,
                "examples": [p for p in rows if rows[p] == peak],
            }
    return out


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
