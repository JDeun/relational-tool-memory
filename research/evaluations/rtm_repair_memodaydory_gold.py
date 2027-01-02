"""GOLD. Freeze routes and trained read probabilities before public-law scoring."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_lead as l
import rtm_repair_memodaydory_nickel as n
import rtm_repair_memodaydory_tin as t
import torch


def select(law, p, h, c, b):
    gain = (1 - 2 * b) * (2 * Q(p) - 1)
    return law.plan(gain, h, c)[1]


def margins(rows):
    return [[int(64 * (2 * p - 1)) for p in r] for r in rows]


def bits(rows):
    return [[int(p >= 0.5) for p in r] for r in rows]


def routes(errors, probabilities):
    e = [Q(v, 1024) for v in errors]
    law = t.Law(e[:3], e[3], e[4])
    independent = t.Law(e[:3], e[3], 0)
    trees = []
    seen = {}

    def intern(tree):
        if tree not in seen:
            seen[tree] = len(trees)
            trees.append(tree)
        return seen[tree]

    fixed = [intern((k,) * 8) for k in range(2)]
    signatures = {}
    for h, c in product(t.H, t.C):
        key = f"{h}|{c}"
        by_margin = {}
        for margin in range(-64, 65, 2):
            g = Q(margin, 64)
            by_margin[str(margin)] = [
                intern(law.plan(g, h, c)[1]),
                intern(law.plan(g, h, c, 0)[1]),
                intern(independent.plan(g, h, c)[1]),
            ]
        signatures[key] = {"lookup": by_margin, "route": intern(law.plan(1, 1, c)[1])}
        own = {}
        for k, rows in probabilities.items():
            own[k] = [
                [[intern(select(law, p, h, c, b)) for b in (0, 1)] for p in row]
                for row in rows
            ]
        signatures[key]["own"] = own
    return {
        "trees": trees,
        "keep": fixed[0],
        "always": fixed[1],
        "lookup": signatures,
        "bits": {k: bits(v) for k, v in probabilities.items()},
        "margin": margins(probabilities["table"]),
    }


@torch.no_grad()
def freeze(model):
    outputs, errors = n.predict(model)
    scores = {k: v.tolist() for k, v in outputs.items()}
    scores["table"] = [[x / 64 for x in row] for row in model["m"]]
    return {
        "seed": model["seed"],
        "scores": scores,
        "errors": errors,
        **routes(model["rates"], scores),
    }


if __name__ == "__main__":
    l.c.f.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(m["seed"] for m in models) != l.SEEDS:
        raise ValueError("unexpected training seeds")
    print(json.dumps([freeze(m) for m in models], sort_keys=True, allow_nan=False))
