"""GYPSUM. Compile calibrated read plans before evaluating the new predictors."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import rtm_repair_memodaydory_carbon as a
import rtm_repair_memodaydory_tin as t

PRICE = Q(1, 1024)
SEEDS = (1703101, 1703102, 1703103)


def terms(m, b, h, hidden):
    z = Q(m - 32, 32)
    return (abs(z) / 2, h / 2) if hidden else ((1 - 2 * b) * z, h)


def conditions():
    yield "fixed", Q(0), 3
    yield "blind", Q(0), 0
    for n in a.SIZES:
        for k in range(n + 1):
            yield f"{n}|{k}", a.posterior(n, k), 3


def freeze(model):
    errors = [Q(v, 1024) for v in model["rates"]]
    plans = {}
    seen = {}
    trees = []

    def index(tree):
        if tree not in seen:
            seen[tree] = len(trees)
            trees.append(tree)
        return seen[tree]

    for label, delta, limit in conditions():
        law = t.Law(errors[:3], errors[3], errors[4], delta)

        def compile_site(hidden, law=law, limit=limit):
            seq = []
            for row in model["m"]:
                for m in row:
                    for b in (0, 1):
                        for h in t.H:
                            g, loss = terms(m, b, h, hidden)
                            _, tree = law.plan(g, loss, PRICE, limit)
                            seq.append(index(tree))
                            if hidden and b and seq[-1] != seq[-3]:
                                raise ArithmeticError("polarity changed plan")
            return seq

        plans[label] = {
            name: compile_site(hide)
            for name, hide in (("signed", False), ("hidden", True))
        }
    return {
        "seed": model["seed"],
        "bits": model["bits"],
        "trees": trees,
        "plans": plans,
    }


if __name__ == "__main__":
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(x["seed"] for x in models) != SEEDS:
        raise ValueError("unexpected training run")
    print(json.dumps([freeze(x) for x in models], sort_keys=True, allow_nan=False))
