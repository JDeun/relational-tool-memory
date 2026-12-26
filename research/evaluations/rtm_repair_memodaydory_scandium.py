"""SCANDIUM. Fresh fits and policies for a new grid before the environment is scored."""

import json

import rtm_repair_memodaydory_osmium as o
import torch

s = o.s
l = s.l
SEEDS = (1713101, 1713102, 1713103)
KS = (5, 11, 17, 23, 29)
RATES = tuple(k / 4 for k in KS)
KEYS = (
    "main",
    "main_exact",
    "middle",
    "middle_exact",
    "no_gate",
    "no_late",
    "reverse",
    "blind_copy",
    "passive",
    "linear",
    "nonlinear",
    "output",
)


def index(rows):
    items = list(map(tuple, rows.tolist()))
    lookup = {h: i for i, h in enumerate(items)}

    def opposite(d, x1, x2, y1, y2, q, k):
        return lookup[d, x1, x2, -y1, -y2, q, k]

    return [opposite(*h) for h in items]


@torch.no_grad()
def freeze(model):
    seed = model["seed"]
    taps = l.context(seed)
    rows = l.grid(RATES)
    weights = {k: torch.tensor(w, dtype=l.DT) for k, w in model["weights"].items()}
    law = o.t.Law()
    trees = {}
    paths = {}
    vals = {}
    errors = {}
    for key in KEYS:
        pair = o.reads(key, rows, taps, weights)
        vals[key] = pair
        paths[key] = o.codes(*pair, key, law, trees)
        if key.endswith("_exact"):
            basic = key.removesuffix("_exact")
            errors[basic] = max(
                float((x - y).abs().max())
                for x, y in zip(pair, vals[basic], strict=True)
            )
            if errors[basic] > l.g.s.TOL or paths[key] != paths[basic]:
                raise ArithmeticError("direct mismatch")
    x, y = vals["main"]
    for name in ("magnitude", "route", "skip", "keep", "always"):
        paths[name] = o.codes(
            y.abs() if name == "magnitude" else x, y, name, law, trees
        )
    return {
        **model,
        "trees": list(trees),
        "paths": paths,
        "max_abs": errors,
        "permutation": index(rows),
    }


if __name__ == "__main__":
    l.g.f.u.setup()
    print(
        json.dumps(
            [freeze(s.train(seed)) for seed in SEEDS], sort_keys=True, allow_nan=False
        )
    )
