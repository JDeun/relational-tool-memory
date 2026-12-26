"""NICKEL. Score trained read sites on a separate finite probability law."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_cobalt as c
import rtm_repair_memodaydory_galena as a
import torch


def assess(left, right):
    return {
        "hidden": c.g.diff(left.hidden, right.hidden),
        "stored": c.g.cache_error(left.stored, right.stored),
    }


@torch.no_grad()
def predict(model):
    g = c.g
    a0 = g.prepare(model["seed"])
    x = c.f.j.features(torch.arange(80))
    weights = {k: torch.tensor(z, dtype=c.f.u.DT) for k, z in model["weights"].items()}
    out = {
        k: c.f.r.predict((a0.ctx.net, a0.ctx.mem), x, weights[k], k) for k in c.OTHERS
    }
    base = g.run(a0, 4, torch.zeros(80, dtype=torch.bool), None)
    out["output"] = c.output(base.hidden, x, weights["output"])
    errors = {}
    for h in g.SITES:
        key = f"site{h}"
        t = weights[key]
        current = c.read(a0, h, x, t, "matrix")
        direct = c.read(a0, h, x, t)
        out[key] = c.f.j.head(current.hidden, t)
        out[key + "_exact"] = c.f.j.head(direct.hidden, t)
        for mode in ("remove", "reverse"):
            out[key + "_" + mode] = c.f.j.head(
                c.read(a0, h, x, t, "matrix", mode).hidden, t
            )
        y, z = out[key], out[key + "_exact"]
        errors[key] = {
            **assess(current, direct),
            "clean_cache": g.cache_error(current.stored, base.stored),
            "score": g.diff(y, z),
            "bits": int(((y >= 0.5) != (z >= 0.5)).sum()),
        }
    return out, errors


def plan(book, learned, n, channel, independent):
    return a.m.compile_rule(book, learned, n, *channel, 3, independent)


def evaluate(book, truth, model):
    outputs, errors = predict(model)
    results = {}
    for key, y in outputs.items():
        scores = {}
        for col, (h, n) in enumerate(a.m.USES.items()):
            learned = a.estimate(y[:, col].tolist(), model["counts"])
            scores[h] = {}
            for name, channel in a.CHANNELS.items():
                policies = {
                    tag: plan(book, learned, n, channel, ind)
                    for tag, ind in (("mixed", False), ("independent", True))
                }
                target = [truth[d][h] for d in ("fresh", "original")]
                scores[h][name] = {
                    k: a.m.price(book, target, n, *channel, rule, 3)
                    for k, rule in policies.items()
                }
        results[key] = scores
    return {
        "seed": model["seed"],
        "scores": results,
        "errors": errors,
        "same": {key: results[key] == results[key + "_exact"] for key in errors},
    }


def study(models):
    if tuple(v["seed"] for v in models) != c.SEEDS:
        raise ValueError("training run")
    book = a.m.z.compile_book()
    truth = a.m.a.laws()
    return [evaluate(book, truth, model) for model in models]


if __name__ == "__main__":
    c.f.u.setup()
    print(
        json.dumps(
            study(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            default=float,
            allow_nan=False,
        )
    )
