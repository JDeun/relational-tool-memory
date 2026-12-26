"""RHODIUM. Score frozen questions with or without filling tied evidence sums."""

import json
import sys
from math import isfinite, lcm
from pathlib import Path

SEEDS = (1723101, 1723102, 1723103)
BASE = (
    "site0",
    "site4",
    "split",
    "site0_exact",
    "site4_exact",
    "split_exact",
    "split_off",
    "split_reverse",
    "linear",
    "nonlinear",
    "output",
    "ols",
)
PATHS = {"scalar", *BASE, *(k + "_filled" for k in BASE)}


def scaled(panel):
    den = lcm(*(p.denominator for row in panel for p in row))
    result = [[int(p * den) for p in row] for row in panel]
    if sum(map(sum, result)) != den or any(v < 0 for row in result for v in row):
        raise ArithmeticError("invalid probability panel")
    return result


def answers(scores, original):
    if (
        len(scores) != 4
        or len(original) != 4
        or not all(isfinite(v) for v in (*scores, *original))
    ):
        raise ValueError("expected four finite scores")
    signs = tuple(1 if v >= 0 else -1 for v in scores)
    adjusted = tuple(sign * abs(v) for sign, v in zip(signs, original, strict=True))
    return signs, adjusted


def summary(row):
    mass, joint, invalid, *correct = row
    if not (
        mass > 0
        and 0 <= joint <= min(correct) <= max(correct) <= mass
        and 0 <= invalid <= mass - joint
    ):
        raise ArithmeticError("inconsistent events")
    return {
        "hit": sum(correct) / (4 * mass),
        "joint": joint / mass,
        "invalid": invalid / mass,
        "qhit": [v / mass for v in correct],
    }


def score(panel, truth, predictions, original):
    """Accumulate exact event counts. Only squared errors require floating point."""
    states = [[0] * 7 for _ in truth]
    mse = [0.0] * 4
    adjusted_mse = [0.0] * 4
    for weights, raw, old in zip(panel, predictions, original, strict=True):
        signs, adjusted = answers(raw, old)
        invalid = signs[0] * signs[1] != signs[2]
        for count, target, row in zip(weights, truth, states, strict=True):
            row[0] += count
            row[1] += count * (signs == target)
            row[2] += count * invalid
            for i, y in enumerate(target):
                row[3 + i] += count * (signs[i] == y)
                mse[i] += count * (raw[i] - y) ** 2
                adjusted_mse[i] += count * (adjusted[i] - y) ** 2
    overall = [sum(v) for v in zip(*states, strict=True)]
    den = overall[0]
    worlds = [summary(s) for s in states]
    omit = [summary([a - b for a, b in zip(overall, s, strict=True)]) for s in states]
    return {
        **summary(overall),
        "worlds": worlds,
        "omit": omit,
        "worst": min(v["joint"] for v in worlds),
        "mse": sum(mse) / (4 * den),
        "adjusted_mse": sum(adjusted_mse) / (4 * den),
        "qmse": [v / den for v in mse],
        "adjusted_qmse": [v / den for v in adjusted_mse],
    }


def study(models):
    import rtm_repair_memodaydory_lanthanum as l

    if tuple(m["seed"] for m in models) != SEEDS:
        raise ValueError("wrong seeds")
    truth = [tuple(l.targets(w)) for w in l.WORLDS]
    panels = {str(p): scaled(l.panel(p)) for p in l.PRIORS}
    if any(len(v) != len(l.GRID) for v in panels.values()):
        raise ValueError("grid mismatch")
    out = []
    for model in models:
        paths = model["scores"]
        if set(paths) != PATHS:
            raise ValueError("unexpected methods")
        results = {}
        for key, panel in panels.items():
            results[key] = {
                k: score(panel, truth, v, paths[k.removesuffix("_filled")])
                for k, v in paths.items()
            }
        out.append({"seed": model["seed"], "scores": results, "world_order": l.WORLDS})
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            study(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
        )
    )
