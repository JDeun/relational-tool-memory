"""RADIUM. Transfer a fixed two-stage read after inspecting disjoint tool pairs."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from math import lcm
from pathlib import Path

import rtm_repair_memodaydory_sapphire as a
import rtm_repair_memodaydory_sulfur as s
import rtm_repair_memodaydory_tin as t

KS = (5, 11, 17, 23, 29)
PI = a.PRIORS
SIZES = a.SIZES
USES = (1, 16, 256)
COST = Q(1, 1024)
SEEDS = (1713101, 1713102, 1713103)


def nested(x):
    return tuple(nested(v) for v in x) if isinstance(x, list) else x


def panel(pi):
    cases = []
    for h, q, k in product(s.histories(), (0, 1), KS):
        masses = [Q(), Q()]
        for u, v, w in s.worlds(h, pi, Q(k, 64), "marked"):
            masses[int((u, v)[q] > 0)] += w
        cases.append((q, *masses))
    d = lcm(*(x.denominator for _, z, y in cases for x in (z, y)))
    if sum(z + y for _, z, y in cases) != 2 * len(KS):
        raise ArithmeticError("panel")
    return [(q, int(z * d), int(y * d)) for q, z, y in cases]


def check_map(perm):
    rows = list(product(s.histories(), (0, 1), KS))
    if sorted(perm) != list(range(len(rows))):
        raise ValueError("permutation")
    for (h, q, k), i in zip(rows, perm, strict=True):
        if rows[i] != ((*h[:3], -h[3], -h[4]), q, k):
            raise ValueError("intervention")


def branch_counts(law, tree):
    return tuple(int(x * law.scale) for x in law.replay(tree))


def evaluate(panel, method, counts, order, invert, scale):
    # Units of 1/32. For N=0, P(B0 wrong and B0 changed)= (1-H)/4.
    # For N=1 and a correct fixed sign, B0 changes with probability 1/2.
    fix = lost = read = r = f = total = 0
    for (q, z, y), i in zip(panel, order, strict=True):
        sign = method["sign"][i] * (-1 if invert and q else 1)
        right = y if sign == 1 else z
        mass = y + z
        for h, j in zip((1, 6), method["policy"][i], strict=True):
            b0, b1, rr, ff = counts[j]
            total += 32 * scale * mass
            read += 32 * (b0 + b1) * mass
            r += 32 * rr * mass
            f += 32 * ff * mass
            fix += mass * (8 - h) * b0 + 16 * right * b1
            lost += mass * (8 + h) * b0 + 16 * (mass - right) * b1
    if 2 * (fix + lost) != read or not 0 <= read <= total:
        raise ArithmeticError("answer mass")
    return {
        "hit": Q(39, 64) + Q(fix - lost, total),
        "read": Q(read, total),
        "fix": Q(fix, total),
        "lose": Q(lost, total),
        "R": Q(r, total),
        "F": Q(f, total),
        "net": Q(fix - lost, total) - COST * Q(r + 3 * f, total),
    }


def blend(x, y, p):
    return {k: (1 - p) * x[k] + p * y[k] for k in x}


def charge(row, n):
    return {**row, "after": {str(m): row["net"] - 2 * n * COST / m for m in USES}}


def study(model, panels):
    law = t.Law()
    counts = [branch_counts(law, tree) for tree in nested(model["trees"])]
    perm = model["permutation"]
    check_map(perm)
    out = {}
    for key, path in model["paths"].items():
        scores = {}
        for pi, rows in panels.items():
            up = evaluate(rows, path, counts, range(len(perm)), False, law.scale)
            down = evaluate(rows, path, counts, perm, True, law.scale)
            scores[pi] = up, down
        for pi in PI:
            if scores[pi][0] != scores[1 - pi][1]:
                raise ArithmeticError("mirror law")
        methods = {}
        for n in SIZES:
            prior = {pi: blend(u, v, a.minus(pi, n)) for pi, (u, v) in scores.items()}
            mix = blend(prior[PI[0]], prior[PI[2]], Q(1, 2))
            methods[str(n)] = {
                str(p): charge(r, n) for p, r in {**prior, "mix": mix}.items()
            }
        out[key] = methods
    for key in ("main", "middle"):
        if out[key] != out[key + "_exact"]:
            raise ArithmeticError("direct mismatch")
    return {"seed": model["seed"], "scores": out}


if __name__ == "__main__":
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(x["seed"] for x in models) != SEEDS:
        raise ValueError("unexpected models")
    panels = {p: panel(p) for p in PI}
    print(
        json.dumps(
            [study(m, panels) for m in models],
            sort_keys=True,
            default=float,
            allow_nan=False,
        )
    )
