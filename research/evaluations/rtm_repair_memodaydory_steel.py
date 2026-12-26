"""STEEL. Score frozen selective reads, integrating the fair current answer exactly."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from math import lcm
from pathlib import Path

import rtm_repair_memodaydory_helium as h
import rtm_repair_memodaydory_tin as t

SEEDS = (1712101, 1712102, 1712103)
KS = (3, 5, 7, 9, 11, 13)
PRICE = Q(1, 1024)
BASE = Q(39, 64)
GROUPS = ("I", "C", "mix", "q0", "q1", "D0", "D1", *(f"r{k}" for k in KS))


def tuples(tree):
    return tuple(map(tuples, tree)) if isinstance(tree, list) else tree


def panel(pi):
    rows = []
    for hist, q, k in product(h.histories(), (0, 1), KS):
        m, u, v, _ = h.posterior(hist, pi, Q(k, 32))
        mu = (u, v)[q]
        rows.append(((f"q{q}", f"D{hist[0]}", f"r{k}"), m, m * mu))
    den = lcm(*(x.denominator for _, m, eta in rows for x in (m, eta)))
    if sum(m for _, m, _ in rows) != 2 * len(KS):
        raise ArithmeticError("invalid history law")
    return [(tags, int(m * den), int(eta * den)) for tags, m, eta in rows]


def oracle(rows, law):
    signs = []
    policies = []
    for _, mass, signed in rows:
        signs.append(h.optimal(signed))
        policies.append(
            [
                law.plan(Q(abs(signed), 2 * mass), quality / 2, PRICE)[1]
                for quality in t.H
            ]
        )
    return signs, policies


def exposures(law, tree):
    scores = law.replay(tree)
    if any(law.scale % x.denominator for x in scores):
        raise ArithmeticError("unexpected control denominator")
    return tuple(int(v * law.scale) for v in scores)


def gains(mass, signed, sign, quality, counts, flip):
    """Return integer contributions in units of 1/(32 * history and control scales).

    A fixed sign differs from a fair B0 half the time. A forced flip changes
    every selected answer, but is then independent of the target for N=1.
    """
    a, b, r, f = counts
    weight = 32 * mass
    read = weight * (a + b)
    bias = mass * a * quality
    if flip:
        fixed = read // 2 - 2 * bias
        changed = read
    else:
        fixed = read // 4 - bias + 8 * b * sign * signed
        changed = read // 2
    return fixed, changed - fixed, read, weight * r, weight * f


def summary(row, scale):
    mass, *scores = row
    fix, lose, read, r, f = (Q(x, mass * scale) for x in scores)
    if not 0 <= fix + lose <= read <= 1 or min(fix, lose) < 0 or r + f > t.BUDGET:
        raise ArithmeticError("bad decision masses")
    return {
        "hit": BASE + fix - lose,
        "fix": fix,
        "lose": lose,
        "read": read,
        "changed": fix + lose,
        "R": r,
        "F": f,
        "net": fix - lose - PRICE * (r + 3 * f),
    }


def add(row, mass, values):
    row[0] += 32 * mass
    for i, v in enumerate(values, 1):
        row[i] += v


def score(rows, signs, policies, devices, flip=False):
    sums = {k: [0] * 6 for k in GROUPS}
    scale = devices["I"].scale
    if devices["C"].scale != scale:
        raise ArithmeticError("unequal device scales")
    for (tags, mass, signed), sign, choices in zip(rows, signs, policies, strict=True):
        if sign not in h.SIGNS and not flip:
            raise ValueError("invalid sign")
        for quality, tree in zip(t.H, choices, strict=True):
            for device, law in devices.items():
                values = gains(
                    mass, signed, sign, int(quality * 8), exposures(law, tree), flip
                )
                for key in (device, "mix", *tags):
                    add(sums[key], mass, values)
    result = {k: summary(v, scale) for k, v in sums.items()}
    for group in (("I", "C"), ("q0", "q1"), ("D0", "D1"), tuple(f"r{k}" for k in KS)):
        if any(
            sum(result[k][field] for k in group) != len(group) * x
            for field, x in result["mix"].items()
        ):
            raise ArithmeticError("conditional score mismatch")
    return result


def study(models):
    if tuple(m["seed"] for m in models) != SEEDS:
        raise ValueError("training seeds")
    devices = {"I": t.Law(copy=0), "C": t.Law(copy=1)}
    mixed = t.Law()
    out = [{"seed": m["seed"], "scores": {}} for m in models]
    for pi in h.PRIORS:
        rows = panel(pi)
        upper = score(rows, *oracle(rows, mixed), devices)
        for model, report in zip(models, out, strict=True):
            plans = tuples(model["trees"])
            results = {}
            for key, method in model["paths"].items():
                selected = [[plans[j] for j in pair] for pair in method["policy"]]
                result = score(rows, method["sign"], selected, devices, key == "flip")
                if result["mix"]["net"] > upper["mix"]["net"]:
                    raise ArithmeticError("exceeded mixture oracle")
                results[key] = result
            report["scores"][str(pi)] = {**results, "oracle": upper}
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            study(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            default=float,
            allow_nan=False,
        )
    )
