"""GALLIUM. A common polarity reversal is indistinguishable from a population reversal."""

import json
from fractions import Fraction as Q
from itertools import product

SIGNS = (-1, 1)
WORLDS = tuple(product(SIGNS, repeat=2))
PAIRS = tuple(product(SIGNS, repeat=2))


def raw(s, w, kind):
    pi = Q(1) if kind == "J" else Q(8 + 5 * s, 16)
    p = {pair: Q() for pair in PAIRS}
    for u, axis, e, f in product(SIGNS, repeat=4):
        mass = (pi if axis > 0 else 1 - pi) * Q(4 + 3 * e, 8) * Q(4 + 3 * f, 8) / 2
        p[u * e, u * axis * w * f] += mass
    return p


def agree(s, w, kind):
    return (1 + w * Q(9, 16) * (1 if kind == "J" else Q(5 * s, 8))) / 2


def check():
    rows = []
    for s, w in WORLDS:
        row = {"S": s, "W": w}
        for k in ("T", "J"):
            p = raw(s, w, k)
            a = agree(s, w, k)
            if sum(p.values()) != 1 or any(
                v != (a if x == y else 1 - a) / 2 for (x, y), v in p.items()
            ):
                raise ArithmeticError("product is insufficient")
            if (p == raw(-s, -w, k)) != (k == "T"):
                raise ArithmeticError("reversal")
            row[k] = a
            row[k + "_ordered"] = [p[x] for x in PAIRS]
        rows.append(row)
    if len({(v["T"], v["J"]) for v in rows}) != 4:
        raise ArithmeticError("unidentified law")
    return rows


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True, default=str, allow_nan=False))
