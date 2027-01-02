"""OSMIUM. Freeze reads and query-specific request policies before opening the score law."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import rtm_repair_memodaydory_sodium as s
import rtm_repair_memodaydory_tin as t
import torch

l = s.l
RATES = (1.5, 2.5, 3.5, 4.5, 5.5, 6.5)
PRICE = Q(1, 1024)


def plans(law, name, first, quality):
    if name in ("always", "keep"):
        return (int(name == "always"),) * len(t.CUES)
    if name == "route":
        return law.plan(1, 1, PRICE)[1]
    return law.plan(
        Q(round(64 * first), 128), quality / 2, PRICE, limit=0 if name == "skip" else 3
    )[1]


def codes(first, last, name, law, catalog):
    def index(tree):
        return catalog.setdefault(tree, len(catalog))

    pairs = [[index(plans(law, name, v, h)) for h in t.H] for v in first.tolist()]
    return {"sign": torch.where(last >= 0, 1, -1).tolist(), "policy": pairs}


def reads(name, rows, taps, weights):
    site = 2 if name.startswith("middle") else 0
    blind = name == "blind_copy"
    special = name in ("linear", "nonlinear", "output")
    family = name if special else "internal"
    prefix = name if special or name == "passive" else ""
    kind = "direct" if name.endswith("_exact") else "matrix"
    if name == "passive":
        rows = s.without_controls(rows)
    x = l.features(rows, True, blind)
    y = l.features(rows, False, blind)
    if name == "no_gate":
        x = torch.zeros_like(x)
    if name == "no_late":
        y = torch.zeros_like(y)
    if name == "reverse":
        y = -y
    first = s.predict(taps[site], x, weights[prefix + "gate" + str(site)], family, kind)
    last = s.predict(taps[4], y, weights[prefix + "late"], family, kind)
    return first, last


@torch.no_grad()
def freeze(model):
    seed = model["seed"]
    taps = l.context(seed)
    rows = l.grid(RATES)
    weights = {k: torch.tensor(w, dtype=l.DT) for k, w in model["weights"].items()}
    law = t.Law()
    trees = {}
    paths = {}
    values = {}
    errors = {}
    for key in (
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
    ):
        first, last = reads(key, rows, taps, weights)
        values[key] = (first, last)
        paths[key] = codes(first, last, key, law, trees)
        if key.endswith("_exact"):
            basic = key.removesuffix("_exact")
            errors[basic] = max(
                float((x - y).abs().max())
                for x, y in zip(values[key], values[basic], strict=True)
            )
            if errors[basic] > l.g.s.TOL or paths[key] != paths[basic]:
                raise ArithmeticError("contraction mismatch")
    first, last = values["main"]
    for key in ("magnitude", "route", "skip", "always", "flip", "keep"):
        paths[key] = codes(
            last.abs() if key == "magnitude" else first, last, key, law, trees
        )
    return {
        "seed": seed,
        "trees": list(trees),
        "paths": paths,
        "max_abs": errors,
        "values": {k: [v.tolist() for v in pair] for k, pair in values.items()},
    }


if __name__ == "__main__":
    l.g.f.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(m["seed"] for m in models) != s.SEEDS:
        raise ValueError("training seeds")
    print(json.dumps([freeze(m) for m in models], sort_keys=True, allow_nan=False))
