"""IODINE. Evaluate frozen pre-question reads under the full new observation law."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from math import isfinite
from pathlib import Path

import rtm_repair_memodaydory_rhenium as r

SEEDS = (1722101, 1722102, 1722103)
MODES = ("none", "always", "select", "copy", "blind")
Z = tuple(product(r.SIGNS, repeat=6))
PATHS = {
    f"site{site}{mode}"
    for site in (0, 2, 4)
    for mode in ("", "_exact", "_off", "_reverse")
} | {"linear", "nonlinear", "output", "ols"}
PRICE = Q(1, 64)
# Eight worlds, four T products, two old J products and one new J product.
DEN = 8 * 3**4 * 4**3


def oracle():
    return [
        [r.posterior(history)[1] for history in (z, z + (-1,), z + (1,))] for z in Z
    ]


def panel():
    rows = []
    for z in Z:
        group = []
        for world, mass in r.worlds(z):
            for j in r.SIGNS:
                weight = DEN * mass * Q(3 if j == world[2] else 1, 4)
                if weight.denominator != 1:
                    raise ArithmeticError("invalid mass scale")
                group.append(
                    (r.WORLDS.index(world), r.targets(world), j, weight.numerator)
                )
        rows.append(group)
    if sum(t[-1] for row in rows for t in row) != DEN:
        raise ArithmeticError("unnormalized world panel")
    return rows


def branch(z, mode, j):
    """A paid duplicate has no new information. The blind control counts it again."""
    if mode == "none" or (mode == "select" and z[4] == z[5]):
        return 0, 0
    if mode == "copy":
        return 0, 1
    if mode == "blind":
        return 1 + int(z[4] > 0), 1
    if mode not in ("always", "select"):
        raise ValueError("unknown mode")
    return 1 + int(j > 0), 1


def sign(scores):
    return tuple(1 if v >= 0 else -1 for v in scores)


def empty():
    # mass, calls, joint hits, four hits, four fixes, four losses, four squared errors
    return [0] * 19


def add(row, truth, before, answer, scores, calls, weight):
    row[0] += weight
    row[1] += weight * calls
    row[2] += weight * (answer == truth)
    for i, t in enumerate(truth):
        old = before[i] == t
        new = answer[i] == t
        row[3 + i] += weight * new
        row[7 + i] += weight * (new and not old)
        row[11 + i] += weight * (old and not new)
        row[15 + i] += weight * (float(scores[i]) - t) ** 2


def combine(rows):
    return [sum(col) for col in zip(*rows, strict=True)]


def summary(row):
    mass, requests, all_hit = row[:3]
    if mass <= 0 or not 0 <= requests <= mass or not 0 <= all_hit <= min(row[3:7]):
        raise ArithmeticError("invalid group")

    def questions(start):
        return [v / mass for v in row[start : start + 4]]

    hit, fix, lose = (Q(sum(row[k : k + 4]), 4 * mass) for k in (3, 7, 11))
    calls = Q(requests, mass)
    cost = calls * PRICE / 4
    mse = questions(15)
    return {
        "hit": hit,
        "joint": Q(all_hit, mass),
        "qhit": questions(3),
        "fix": fix,
        "lose": lose,
        "qfix": questions(7),
        "qlose": questions(11),
        "qmse": mse,
        "mse": sum(mse) / 4,
        "qbrier": [v / 4 for v in mse],
        "calls": calls,
        "cost": cost,
        "net": fix - lose - cost,
        "utility": hit - cost,
    }


def evaluate(scores, rows):
    results = {}
    for mode in MODES:
        states = [empty() for _ in r.WORLDS]
        for z, choices, group in zip(Z, scores, rows, strict=True):
            pred = [sign(m) for m in choices]
            for i, target, j, weight in group:
                selected, calls = branch(z, mode, j)
                add(
                    states[i],
                    target,
                    pred[0],
                    pred[selected],
                    choices[selected],
                    calls,
                    weight,
                )
        if any(x[0] * len(states) != DEN for x in states):
            raise ArithmeticError("world mass")
        result = summary(combine(states))
        if mode == "select":
            results["worlds"] = [summary(x) for x in states]
            results["omit"] = [
                summary(combine(states[:i] + states[i + 1 :]))
                for i in range(len(states))
            ]
            for k in ("hit", "joint", "fix", "lose", "calls", "net"):
                for split in ("worlds", "omit"):
                    if sum(v[k] for v in results[split]) != len(states) * result[k]:
                        raise ArithmeticError("world reconstruction")
        results[mode] = result
        if result["hit"] - results["none"]["hit"] != result["fix"] - result["lose"]:
            raise ArithmeticError("answer accounting")
    if (
        results["copy"]["hit"] != results["none"]["hit"]
        or results["copy"]["joint"] != results["none"]["joint"]
    ):
        raise ArithmeticError("duplicate leaked")
    return results


def study(models):
    if tuple(m["seed"] for m in models) != SEEDS:
        raise ValueError("wrong seeds")
    rows = panel()
    ref = evaluate(oracle(), rows)
    out = []
    for model in models:
        scores = model["scores"]
        if set(scores) != PATHS:
            raise ValueError("unexpected paths")
        for matrix in scores.values():
            if len(matrix) != 64 or any(
                len(group) != 3
                or any(len(m) != 4 or not all(isfinite(y) for y in m) for m in group)
                for group in matrix
            ):
                raise ValueError("score dimensions or finiteness")
        paths = {k: evaluate(v, rows) for k, v in scores.items()}
        for value in paths.values():
            for mode in ("none", "always", "select", "copy"):
                if value[mode]["hit"] > ref[mode]["hit"]:
                    raise ArithmeticError("marginal Bayes bound")
        out.append(
            {
                "seed": model["seed"],
                "paths": {**paths, "oracle": ref},
                "world_order": r.WORLDS,
                "simultaneous_reversal": [
                    r.WORLDS.index(tuple(-x for x in w)) for w in r.WORLDS
                ],
            }
        )
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            study(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
            default=float,
        )
    )
