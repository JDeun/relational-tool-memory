"""ORYX. Decide whether a source should be challenged on the opposite input."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

STATES = tuple(
    (sign * r, b, h) for sign, (r, b), h in product((-1, 1), ((7, 2), (2, 7)), (0, 3))
)
ALLOWED = {"single": "X", "same": "XY", "opposite": "XZ", "free": "XYZ"}
DEN = 128
HORIZON = 8


def joint(state, x, y, arm):
    """Integer pair likelihood in units of 1/1024."""
    if arm not in ("Y", "Z") or x not in (-1, 1) or y not in (-1, 1):
        raise ValueError("bad pair")
    r, b, h = state
    fresh = 64 + (x + y) * r * b + x * y * b * b
    repeat = 2 * (64 + x * r * b) * int(y == (x if arm == "Y" else -x))
    return (4 - h) * fresh + h * repeat


def classes(arm):
    out = {}
    for s in STATES:
        key = tuple(joint(s, x, y, arm) for x, y in product((-1, 1), repeat=2))
        if sum(key) != 1024:
            raise ArithmeticError("pair mass")
        out.setdefault(key, []).append(s)
    return [{"counts": k, "states": v} for k, v in sorted(out.items())]


def update(w, last, arm, y):
    if arm == "X":
        return tuple(
            v * (64 + y * r * b) for v, (r, b, _) in zip(w, STATES, strict=True)
        )
    if last == 0:
        raise ValueError("no pending observation")
    result = []
    for v, state in zip(w, STATES, strict=True):
        r, b, _ = state
        prev, rem = divmod(v, 64 + last * r * b)
        if rem:
            raise ArithmeticError("not conditioned on a first probe")
        result.append(prev * 16 * joint(state, last, y, arm))
    return tuple(result)


def stop(w):
    total = sum(w)
    signal = sum(v * r for v, (r, _, _) in zip(w, STATES, strict=True))
    choices = (11 * total, 8 * total + signal, 8 * total - signal)
    return 128 * max(choices), (0, 1, -1)[choices.index(max(choices))]


def solve(method, cost, horizon=HORIZON):
    @cache
    def visit(w, last, left):
        value, tree = stop(w)
        value *= DEN**left
        if left:
            fee = cost * sum(w) * DEN**left
            for arm in ALLOWED[method] if last else "X":
                (a, l), (b, r) = (
                    visit(update(w, last, arm, y), y if arm == "X" else 0, left - 1)
                    for y in (-1, 1)
                )
                if a + b - fee > value:
                    value = a + b - fee
                    tree = arm, l, r
        return value, tree

    val, t = visit((1,) * 8, 0, horizon)
    visit.cache_clear()
    return {"net": str(Q(val, 2048 * 8 * DEN**horizon)), "tree": t}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "classes": {a: classes(a) for a in "YZ"},
                "plans": {str(c): {m: solve(m, c) for m in ALLOWED} for c in (0, 1, 4)},
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
