"""FLUORINE. Freeze predictions before applying the three population measures."""

import json
import sys
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_ruthenium as r
import torch

GRID = tuple(product((-4, -2, 0, 2, 4), (-4, -2, 0, 2, 4), (-2, -1, 1, 2)))


def scalar(row):
    a, b, h = (1 if v >= 0 else -1 for v in row)
    return [a * h, b * h, a * b, h]


def direct_error(a, b):
    err = float((a - b).abs().max())
    if not err <= r.t.TOL or not torch.equal(a >= 0, b >= 0):
        raise ArithmeticError("non-equivalent exact reduction")
    return err


@torch.no_grad()
def freeze(model):
    stack = r.t.make(model["seed"])
    totals = torch.tensor(GRID, dtype=r.DT)
    scores = {"scalar": [scalar(row) for row in GRID]}
    errors = {}
    for name in r.KEYS:
        w = torch.tensor(model["weights"][name], dtype=r.DT)
        for filled in (False, True):
            end = "_filled" if filled else ""
            y = r.infer(stack, name, totals, w, filled)
            scores[name + end] = y.tolist()
            if name in ("split", "site0", "site4"):
                reduced = r.infer(stack, name, totals, w, filled, True)
                errors[name + end] = direct_error(y, reduced)
                scores[name + "_exact" + end] = reduced.tolist()
            if name == "split":
                for label, k in (("_off", 0), ("_reverse", -1)):
                    changed = w.clone()
                    changed[:96] *= k
                    altered = r.infer(stack, name, totals, changed, filled)
                    if not k:
                        base = r.c.head(r.t.baseline(stack), w)
                        errors["off" + end] = direct_error(
                            altered, base.expand(len(y), -1)
                        )
                    scores[name + label + end] = altered.tolist()
    return {"seed": model["seed"], "scores": scores, "errors": errors}


if __name__ == "__main__":
    r.t.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(m["seed"] for m in models) != r.SEEDS:
        raise ValueError("training seeds")
    print(json.dumps([freeze(m) for m in models], sort_keys=True, allow_nan=False))
