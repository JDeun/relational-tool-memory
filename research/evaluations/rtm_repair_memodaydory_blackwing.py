"""Infer unknown paired failure dynamics without observing the regimes."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import exp, fsum, log
from random import Random

import rtm_repair_memodaydory_stormcrow as s

SEEDS = range(39701001, 39701013)
GRID = list(
    product(
        (Q(2, 5), Q(3, 5)),
        (Q(-5, 8), Q(-3, 8), Q(3, 8), Q(5, 8)),
        ((Q(1, 10), Q(9, 10)), (Q(1, 4), Q(3, 4))),
    )
)
MODES = {"adjacent": (1, 1, 1), "skip": (2, 2, 2), "varied": (1, 2, 3), "split": None}


@cache
def laws(gaps):
    return [tuple(map(float, s.law(m, gaps).values())) for m in GRID]


def fit(hist, gaps):
    if gaps is None:
        return [1 / len(GRID)] * len(GRID)
    scores = [
        fsum(k * log(w) for k, w in zip(hist, d, strict=True)) for d in laws(gaps)
    ]
    weights = [exp(v - max(scores)) for v in scores]
    return [a / fsum(weights) for a in weights]


def guess(d):
    return 0.5 if abs(d) < 1e-12 else float(d > 0)


def evaluate(w, j):
    dist = laws((1,) * 4)
    pos = fsum(
        x for x, m in zip(w, GRID, strict=True) if (m[1] > 0) == (GRID[j][1] > 0)
    )
    hit = brier = bound = 0.0
    for i in range(0, 32, 2):
        x, y = (
            fsum(v * d[k] for v, d in zip(w, dist, strict=True)) for k in (i, i + 1)
        )
        a, b = dist[j][i : i + 2]
        p = y / (x + y)
        hit += a + (b - a) * guess(2 * p - 1)
        brier += a * p**2 + b * (1 - p) ** 2
        bound += max(a, b)
    assert hit <= bound + 1e-12
    return {
        "mass": w[j],
        "sign": guess(2 * pos - 1),
        "hit": hit,
        "brier": brier,
        "loss": bound - hit,
    }


def average(rows):
    return {k: fsum(r[k] for r in rows) / len(rows) for k in rows[0]}


def study(seeds=SEEDS):
    cells = {}
    for j in range(len(GRID)):
        for mode, gaps in MODES.items():
            out = {"16": [], "256": []}
            for seed in seeds:
                rng = Random(seed + 100 * j + 10000 * list(MODES).index(mode))
                samples = rng.choices(
                    range(16), weights=laws(gaps)[j] if gaps else None, k=256
                )
                for k, obs in out.items():
                    hist = [samples[: int(k)].count(i) for i in range(16)]
                    obs.append(evaluate(fit(hist, gaps), j))
            for n, rows in out.items():
                cells.setdefault(n, {}).setdefault(mode, []).append(average(rows))
    scores = {
        n: {m: average(v) for m, v in table.items()} for n, table in cells.items()
    }
    gaps = {}
    for m in ("skip", "split", "varied"):
        for key, sign in (("hit", 1), ("brier", -1)):
            diffs = [
                sign * (a[key] - b[key])
                for a, b in zip(cells["256"]["adjacent"], cells["256"][m], strict=True)
            ]
            gaps[m + "_" + key] = {
                "wins": sum(d > 1e-12 for d in diffs),
                "minimum": min(diffs),
                "leave": (fsum(diffs) - max(diffs)) / 15,
            }
    return {"means": scores, "by_environment": cells, "margin": gaps}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
