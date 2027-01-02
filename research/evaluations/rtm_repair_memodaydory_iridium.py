"""IRIDIUM. Freeze scores of all possible reference outcomes on new support."""

import json
import sys
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_calcium as c
import torch

t = c.t
m = c.m
Z = tuple(product((-1, 1), repeat=6))
EVENTS = (0, -1, 1)


def sums(z, y=0):
    return sum(z[:2]), sum(z[2:4]), sum(z[4:]) + y


def grid():
    return [sums(z, y) for z in Z for y in EVENTS]


def verify(x, y):
    err = float((x - y).abs().max())
    if not err <= t.TOL or not torch.equal(x >= 0, y >= 0):
        raise ArithmeticError("decision mismatch")
    return err


@torch.no_grad()
def freeze(model):
    stack = t.make(model["seed"])
    base = t.baseline(stack)
    x = m.features(grid())
    scores = {}
    errors = {}
    for key, params in model["weights"].items():
        w = torch.tensor(params, dtype=t.DT)
        scores[key] = c.predict(stack, base, x, w, key)
        if key.startswith("site"):
            site = int(key[-1])
            delta = c.matrix(x, w)
            for name, scale in (("exact", 1), ("off", 0), ("reverse", -1)):
                h = t.read(stack, delta * scale, site, name == "exact")
                scores[key + "_" + name] = c.head(h, w)
            scores_off = c.head(base, w).expand(len(x), -1)
            errors[key] = verify(scores[key], scores[key + "_exact"])
            errors[key + "_off"] = verify(scores_off, scores[key + "_off"])
    return {
        "seed": model["seed"],
        "scores": {k: v.reshape(len(Z), 3, 4).tolist() for k, v in scores.items()},
        "errors": errors,
        "shared_J": [z[4] != z[5] for z in Z],
    }


if __name__ == "__main__":
    t.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(mo["seed"] for mo in models) != c.SEEDS:
        raise ValueError("training seeds")
    print(
        json.dumps([freeze(model) for model in models], sort_keys=True, allow_nan=False)
    )
