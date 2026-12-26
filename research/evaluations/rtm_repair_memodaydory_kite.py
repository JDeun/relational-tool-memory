"""KITE. Freeze policy trees before sampling an installation."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path

import rtm_repair_memodaydory_finch as f
import rtm_repair_memodaydory_robin as r
import torch

TEST = (F(1, 4), F(3, 8), F(5, 8), F(3, 4))


def device_plan(fit, q, mode):
    approach = "cells" if mode == "cells" else "product"
    link = {"hidden": F(1, 2), "independent": F(0)}.get(mode)
    grid = f.grid(f.rates(fit, approach), q, link)
    return [[v["action"], v["force"], *v["answers"]] for v in grid]


def neural(stack, params, prob, key):
    mode = (
        key
        if key in r.MODES
        else key.removesuffix("_exact")
        if key.endswith("_exact")
        else "mid"
    )
    exact = key.endswith("_exact")
    treatment = (
        key
        if key in ("off", "invert", "forget", "fixed", "clear", "flipgate")
        else "trained"
    )
    h = torch.tensor(f.HISTORIES, dtype=r.DT)
    n = len(h)
    q = torch.full((n,), float(prob), dtype=r.DT)
    if key == "fresh":
        h[:, 5] = 0
    h[:, 5] = h[:, 5] * 2 - 1

    def apply(initial, z, depth):
        return r.step(stack, params[mode], mode, initial, z, q, depth, exact, treatment)

    initial = r.start(stack, n, mode)
    state, _, _, _ = apply(initial, h[:, :3], 0)
    state, now, links, gate = apply(state, h[:, 3:], 1)
    action = r.choose(now, links, h[:, 5] > 0)
    force = r.choose(now, links, h[:, 5] > 0, True)
    answers = [now.argmax(1)]
    logits = [now, links.flatten(1)]
    for j in range(3):
        for sign in (-1, 1):
            check = torch.zeros(n, 3, dtype=r.DT)
            check[:, j] = sign
            _, ans, _, _ = apply(state, check, 2)
            answers.append(ans.argmax(1))
            logits.append(ans)
    rows = torch.stack([action, force, *answers], 1).tolist()
    return rows, torch.cat(logits, 1), gate


def swap(actor, decoder):
    return [[*a[:2], *b[2:]] for a, b in zip(actor, decoder, strict=True)]


@torch.no_grad()
def compile_one(fit, student, levels=TEST):
    if student["device"] != fit["seed"]:
        raise ValueError("different installations")
    stack = r.a.t.make(student["seed"])
    params = {
        k: [torch.tensor(x, dtype=r.DT) for x in student["models"][k]["params"]]
        for k in r.MODES
    }
    conditions = {}
    audit = {}
    for q in levels:
        estimates = {
            k: device_plan(fit, q, k)
            for k in ("product", "cells", "independent", "hidden")
        }
        raw = {}
        gates = {}
        for k in (
            *r.MODES,
            "mid_exact",
            "late_exact",
            "off",
            "invert",
            "forget",
            "fixed",
            "clear",
            "flipgate",
            "fresh",
        ):
            estimates[k], raw[k], gates[k] = neural(stack, params, q, k)
        # Each hybrid reruns both components on every hypothetical branch.
        estimates["mid_act_product_ans"] = swap(
            neural(stack, params, q, "mid")[0], device_plan(fit, q, "product")
        )
        estimates["product_act_mid_ans"] = swap(
            device_plan(fit, q, "product"), neural(stack, params, q, "mid")[0]
        )
        audit[str(q)] = {}
        for mode in ("mid", "late"):
            alt = mode + "_exact"
            audit[str(q)][mode] = {
                "score_error": float((raw[mode] - raw[alt]).abs().max()),
                "policy_diff": sum(
                    a != b for a, b in zip(estimates[mode], estimates[alt], strict=True)
                ),
                "gate_mean": gates[mode].mean(0).tolist(),
                "gate_by_link": [gates[mode][i::2].mean(0).tolist() for i in (0, 1)],
            }
        conditions[str(q)] = estimates
    return {
        "device": student["device"],
        "seed": student["seed"],
        "conditions": conditions,
        "audit": audit,
    }


if __name__ == "__main__":
    r.a.t.setup()
    data, models = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    print(
        json.dumps(
            [
                compile_one(fit, student)
                for fit, student in zip(data, models, strict=True)
            ],
            sort_keys=True,
            allow_nan=False,
        )
    )
