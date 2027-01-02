"""BEAN. Derive sufficient affine comparisons, preserving the original tie order."""

import json
import sys
from fractions import Fraction as Q
from math import lcm
from pathlib import Path

import rtm_repair_memodaydory_kamut as k
import rtm_repair_memodaydory_rice as r


def pay(q, d):
    """Twice the mass numerator at (1, role, wire), bias retention fixed at 1/2."""
    base, arms = r.setup(*q)
    a, ids = d
    if not a:
        return 2 * base[ids[0]], 0, 0
    i, j = ids
    arm = arms[a - 1]
    c = [y - x for x, y in zip(arm[i], arm[j], strict=True)]
    return 2 * (base[i] + c[0] - sum(base) // 64) + c[2], 2 * c[1], 2 * c[3]


def design(book):
    rows = []
    for q, col in zip(r.QUESTIONS, zip(*book, strict=True), strict=True):
        options = sorted(set(col))
        if not 1 <= len(options) <= 3:
            raise ValueError("more than two rival decisions")
        first = pay(q, options[0])
        delta = [
            tuple(v - u for u, v in zip(first, pay(q, d), strict=True))
            for d in options[1:]
        ]
        rows.append({"choices": options, "difference": delta})
    return rows


def exact(a, b, axes):
    z = lcm(a.denominator, b.denominator)
    x, y = int(z * a), int(z * b)
    return [0] + [z * c + x * r + y * t for c, r, t in axes]


def evaluate(data):
    book = k.read(data)
    axes = design(book)
    beliefs = list(map(Q, data["beliefs"]))
    codes = [
        [row["choices"].index(d) for row, d in zip(axes, plan, strict=True)]
        for plan in book
    ]
    ties = 0
    for i, x in enumerate(beliefs):
        for j, y in enumerate(beliefs):
            reference = codes[data["indices"][i][j]]
            for axis, ref in zip(axes, reference, strict=True):
                if axis["difference"]:
                    vals = exact(x, y, axis["difference"])
                    top = max(vals)
                    if vals.index(top) != ref:
                        raise ArithmeticError("decision or tie order changed")
                    ties += vals.count(top) > 1
    unique = len(data["used"])
    return {
        "contexts": axes,
        "ties": ties,
        "plans": unique,
        "decision_bits": (unique - 1).bit_length(),
        "counts_bits": (len(beliefs) ** 2 - 1).bit_length(),
        "contexts_checked": len(beliefs) ** 2 * len(axes),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
