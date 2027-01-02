"""FELDSPAR. Price historical calibration and verify when a read adds information."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_gypsum as g
import rtm_repair_memodaydory_platinum as p
from rtm_repair_memodaydory_carbon import DELTAS, SIZES, mass

SIGNS = ("signed", "hidden")
MODES = ("independent", "copied", "reversed")


def cost(n, uses):
    return n * 4 * g.PRICE / uses


def distribution(n, d, mode):
    if mode == "copied":
        count = int(n > 0)
        return [(n * k, mass(count, k, d)) for k in range(count + 1)]
    if mode not in ("independent", "reversed"):
        raise ValueError("unknown transfer")
    prior = d if mode == "independent" else 1 - d
    return [(k, mass(n, k, prior)) for k in range(n + 1)]


def score(rows, bits, plan, counts, scale):
    totals = {k: [0] * 7 for k in (*bits, "flip")}
    for case, idx in zip(rows, plan, strict=True):
        i, h, b, _, size, bad0, bad1 = case
        for key, acc in totals.items():
            changed = key == "flip" or bits[key][i][h] != b
            p.add(acc, size, bad0, bad1, changed, counts[idx], scale)
    if any(z[0] != 16 * 48 * p.a.TOTAL for z in totals.values()):
        raise ArithmeticError("mass")
    return {k: p.summary(v, scale, g.PRICE) for k, v in totals.items()}


def combine(panel, weights):
    if sum(x[1] for x in weights) != 1:
        raise ArithmeticError("bad posterior mass")
    return {
        k: {
            metric: sum(w * panel[tag][k][metric] for tag, w in weights)
            for metric in methods
        }
        for k, methods in panel[weights[0][0]].items()
    }


def priced(scores, n):
    out = {}
    for key, m in scores.items():
        out[key] = {
            **m,
            "net256": m["net"] - cost(n, 256),
            "net1": m["net"] - cost(n, 1),
        }
    return out


def trial(model, rows):
    answers = model["bits"]
    data = {}
    exact = True
    signed = True
    for d in DELTAS:
        law = p.t.Law(shift=d)
        counts = p.replay(model, law)
        panels = {}
        for sign in SIGNS:
            cases = {}
            for label, policies in model["plans"].items():
                values = score(rows, answers, policies[sign], counts, law.scale)
                exact &= values["site4"] == values["site4_exact"]
                if sign == "signed":
                    signed &= values["flip"] == values["table"]
                cases[label] = values
            current = {k: priced(cases[k], 0) for k in ("fixed", "blind")}
            for mode in MODES:
                for n in SIZES:
                    weights = [(f"{n}|{k}", w) for k, w in distribution(n, d, mode)]
                    current[f"{mode}{n}"] = priced(combine(cases, weights), n)
            panels[sign] = current
        data[str(d)] = panels
    return {"seed": model["seed"], "exact": exact, "signed": signed, "scores": data}


if __name__ == "__main__":
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(m["seed"] for m in models) != g.SEEDS:
        raise ValueError("unexpected training run")
    rows = list(p.cases(p.a.laws()))
    print(
        json.dumps(
            [trial(model, rows) for model in models],
            sort_keys=True,
            default=float,
            allow_nan=False,
        )
    )
