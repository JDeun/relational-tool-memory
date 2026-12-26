"""CHLORINE. Freeze new decisions after identifying terms from anonymous readings."""

import json
import sys
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_vanadium as v
import torch

GRID = tuple(product((-2, -1, 1, 2), (-4, -2, -1, 1, 2, 4), (-2, -1, 1, 2)))


def columns(order, groups):
    result = []
    for group in groups:
        sensors = {order[j] // 2 for j in group}
        if len(sensors) != 1:
            raise ValueError("ambiguous training signal")
        result.append(sensors.pop())
    if sorted(result) != [0, 1, 2]:
        raise ValueError("missing source")
    return result


def signs(y):
    return torch.where(y >= 0, 1, -1).tolist()


@torch.no_grad()
def freeze(model):
    seed = model["seed"]
    stack = v.r.t.make(seed)
    w = torch.tensor(model["weights"]["split"], dtype=v.DT)
    linear = torch.tensor(model["weights"]["linear"], dtype=v.DT)
    # The grid indexes the field actually returned by each resolver.
    # Column order routes input only, without revealing which alias is live.
    order = columns(model["order"], model["groups"])
    x = v.factors(torch.tensor(GRID, dtype=v.DT)[:, order], model["rule"])
    scores = {"scalar": signs(x), "linear": signs(v.linear(x, linear))}
    y = v.predict(stack, x, w)
    other = v.predict(stack, x, w, True)
    err = float((y - other).abs().max())
    if not err <= 1e-10 or signs(y) != signs(other):
        raise ArithmeticError("contraction mismatch")
    scores["split"] = signs(y)
    scores["exact"] = signs(other)
    scores["off"] = signs(v.predict(stack, x * 0, w))
    scores["reverse"] = signs(v.predict(stack, -x, w))
    discovered = [
        (sorted(order[j] for j in ids), polarity) for ids, polarity in model["rule"]
    ]
    return {"seed": seed, "scores": scores, "max_abs": err, "relations": discovered}


if __name__ == "__main__":
    v.r.t.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(m["seed"] for m in models) != v.SEEDS:
        raise ValueError("training seeds")
    print(
        json.dumps([freeze(model) for model in models], sort_keys=True, allow_nan=False)
    )
