"""PLOVER. Joint forecasts and decisions at four unseen switch probabilities."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path

import rtm_repair_memodaydory_kite as k
import rtm_repair_memodaydory_puffin as p
import rtm_repair_memodaydory_raven as raven
import torch

r = k.r
TEST = (F(1, 5), F(2, 5), F(3, 5), F(4, 5))


def forecasts(stack, params, fit, q):
    h = torch.tensor(k.f.HISTORIES, dtype=r.DT)
    h[:, 5] = 2 * h[:, 5] - 1
    prior = torch.full((len(h),), float(q), dtype=r.DT)
    state = r.start(stack, len(h), "mid")
    state, *_ = r.step(stack, params, "mid", state, h[:, :3], prior, 0)
    _, ans, links, _ = r.step(stack, params, "mid", state, h[:, 3:], prior, 1)
    pred = torch.cat(
        [ans.softmax(-1)[:, None], links.softmax(-1).reshape(len(h), 6, 4)], 1
    )
    reference = [raven.masses(fit, raven.encode(fit, q, v)) for v in k.f.HISTORIES]
    return {
        "mid": pred.tolist(),
        "compressed": [
            [list(map(float, row)) for row in forecast] for forecast in reference
        ],
    }


@torch.no_grad()
def compile_installation(data, student):
    fit = data["fit"]
    if fit["seed"] != student["device"] or data["seed"] != fit["seed"]:
        raise ValueError("different installations")
    stack = r.a.t.make(student["seed"])
    params = {
        name: [torch.tensor(x, dtype=r.DT) for x in student["models"][name]["params"]]
        for name in r.MODES
    }
    result = {
        "device": data["seed"],
        "seed": student["seed"],
        "audit": {},
        "conditions": {},
        "forecasts": {},
    }
    for q in TEST:
        policies, audit = p.compile_one(stack, fit, q)
        for mode in ("product", "cells"):
            policies[mode] = k.device_plan(fit, q, mode)
        for mode in r.MODES:
            policies[mode] = k.neural(stack, params, q, mode)[0]
        result["conditions"][str(q)] = policies
        result["audit"][str(q)] = audit
        pred = forecasts(stack, params["mid"], fit, q)
        result["forecasts"][str(q)] = pred
    return result


if __name__ == "__main__":
    r.a.t.setup()
    training, models = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    print(
        json.dumps(
            [compile_installation(d, s) for d, s in zip(training, models, strict=True)],
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
