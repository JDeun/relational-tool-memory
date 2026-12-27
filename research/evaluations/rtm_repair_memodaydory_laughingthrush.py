"""LAUGHINGTHRUSH. Compare stopping objectives with every two-inspection schedule."""

import json
from fractions import Fraction as Q
from itertools import combinations

import rtm_repair_memodaydory_magpiegoose as g
from rtm_repair_memodaydory_magpiegoose import d, s
from rtm_repair_memodaydory_snowpetrel import Detector


def values(plan):
    z = s.report(plan)["overall"]
    return {k: z[k] for k in g.KEYS}


def score(v, w):
    change = 1 - Q(7, 8) ** 7
    stats = [Q(v[k]) * (change if j > 1 else 1) for j, k in enumerate(g.KEYS)]
    return g.objective(stats, w) / 32


def study():
    fixed = {
        f"{i},{j}": values(d.Plan(schedule=(i, j)))
        for i, j in combinations(range(1, 9), 2)
    }
    earliest = min(fixed, key=lambda k: Q(fixed[k]["miss"]))
    best = max(fixed, key=lambda k: Q(fixed[k]["correct"]))
    out = {}
    for w in g.WEIGHTS:
        stop = g.Stop(w)
        row = g.conditional([Q(a, d.SCALE**8) for a in stop.stats])
        winner = max(fixed, key=lambda k, price=w: score(fixed[k], price))
        step = values(Detector(w * 2))
        out[str(w)] = {
            "winner": winner,
            "gap": str(score(row, w) - score(fixed[winner], w)),
            "step_gap": str(score(row, w) - score(step, w)),
            "vs_best": g.dominates(row, fixed[best]),
            "vs_miss": g.dominates(row, fixed[earliest]),
            "row": row,
            "step": step,
        }
    return {"fixed": fixed, "best": best, "fewest_missed": earliest, "results": out}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
