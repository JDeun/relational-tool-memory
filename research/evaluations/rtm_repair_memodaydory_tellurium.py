"""TELLURIUM. Marginalize shared source mistakes before scoring four answers together."""

import json
import sys
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, lcm
from pathlib import Path

SIGNS = (-1, 1)
WORLDS = tuple(product(SIGNS, repeat=3))
GRID = tuple(product((-2, -1, 1, 2), (-4, -2, -1, 1, 2, 4), (-2, -1, 1, 2)))
SEEDS = (1724101, 1724102, 1724103)
METHODS = {"split", "exact", "scalar", "linear", "off", "reverse"}
CAPS = (0, 1, 2, 4, 8)
PRICE = Q(1, 64)
TRIALS = (2, 4, 2)
AGREE = (Q(13, 20), Q(29, 40), Q(4, 5))
CONFLICT = 2 * AGREE[2] * (1 - AGREE[2])


def target(world):
    a, b, w = world
    return a, b, a * b, w


@cache
def source(i, truth, fill, err):
    """Distribution of the effective sum for a single source.

    Average the two placements of each original independently through err.
    A calibration tie triggers a fresh observation before reversing the copy.
    Tool ties use the first 00 sign shared by the original and copy.
    """
    if fill not in ("fair", "fixed") or truth not in SIGNS or not 0 <= err <= 1:
        raise ValueError("invalid source assumptions")
    n = TRIALS[i]
    p = AGREE[i] if truth == 1 else 1 - AGREE[i]
    weights = {z: Q() for z in range(-n, n + 1) if z and (abs(z) == 1 or z % 2 == 0)}
    for k in range(n + 1):
        prob = comb(n, k) * p**k * (1 - p) ** (n - k)
        total = 2 * k - n
        if total:
            weights[total] += prob * (1 - err)
            weights[-total] += prob * err
        else:
            if i == 2:
                pos = p * (1 - err) + (1 - p) * err
            else:
                pos = Q(1, 2) if fill == "fair" else Q(1)
            weights[1] += prob * pos
            weights[-1] += prob * (1 - pos)
    if sum(weights.values()) != 1:
        raise ArithmeticError("source mass")
    return weights


def panel(fill, err):
    """One draw of each source per history. Rows condition on the latent world."""
    groups = []
    for a, b, w in WORLDS:
        u, v, h = [source(i, t, fill, err) for i, t in enumerate((a * w, b * w, w))]
        joint = [u[x] * v[y] * h[j] for x, y, j in GRID]
        den = lcm(*(p.denominator for p in joint))
        masses = [int(p * den) for p in joint]
        if sum(masses) != den:
            raise ArithmeticError("world mass")
        groups.append((masses, den))
    return groups


def summary(row):
    joint, bad, *hits = row
    if not (0 <= joint <= min(hits) <= max(hits) <= 1 and 0 <= bad <= 1 - joint):
        raise ArithmeticError("answer totals")
    return {"joint": joint, "invalid": bad, "hit": sum(hits) / 4, "qhit": hits}


def evaluate(scores, groups, calls):
    worlds = []
    for world, (masses, den) in zip(WORLDS, groups, strict=True):
        truth = target(world)
        counts = [0] * 6
        for row, mass in zip(scores, masses, strict=True):
            counts[0] += mass * (tuple(row) == truth)
            counts[1] += mass * (row[0] * row[1] != row[2])
            for i, y in enumerate(truth):
                counts[2 + i] += mass * (row[i] == y)
        worlds.append([Q(k, den) for k in counts])
    out = summary([sum(xs) / len(worlds) for xs in zip(*worlds, strict=True)])
    out["worlds"] = [summary(w) for w in worlds]
    out["worst"] = min(w[0] for w in worlds)
    out["calls"] = calls
    out["cost"] = PRICE * calls
    out["j_calls"] = CONFLICT
    out["j_cost"] = PRICE * CONFLICT
    for reuse in (1, 16):
        out[f"net{reuse}"] = out["joint"] - out["j_cost"] - out["cost"] / reuse
    return out


def study(models):
    import rtm_repair_memodaydory_cerium as c

    if tuple(m["seed"] for m in models) != SEEDS:
        raise ValueError("unexpected seeds")
    panels = {
        (fill, n): panel(fill, c.error(n)) for fill in ("fair", "fixed") for n in CAPS
    }
    out = []
    for model in models:
        if set(model["scores"]) != METHODS:
            raise ValueError("unexpected paths")
        paths = {}
        for k, scores in model["scores"].items():
            if len(scores) != len(GRID) or any(
                len(row) != 4 or any(y not in SIGNS for y in row) for row in scores
            ):
                raise ValueError("expected four signs per row")
            paths[k] = {
                fill: {
                    str(n): evaluate(scores, panels[fill, n], 3 * c.calls(n))
                    for n in CAPS
                }
                for fill in ("fair", "fixed")
            }
        out.append({"seed": model["seed"], "world_order": WORLDS, "scores": paths})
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
