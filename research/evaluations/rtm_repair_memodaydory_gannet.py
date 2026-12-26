"""GANNET. Freeze SISKIN decisions and re-read every possible reply."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import rtm_repair_memodaydory_finch as finch
import rtm_repair_memodaydory_kite as kite
import rtm_repair_memodaydory_robin as robin
import torch

TEST = tuple(Fraction(n, 16) for n in (3, 7, 9, 13))
MODES = ("trained", "fixed", "clear", "coherent")


def audit(ans, logits):
    stop = ans.softmax(-1)
    joint = logits.softmax(-1).reshape(-1, 3, 2, 4)
    tv = (joint.sum(2) - stop[:, None]).abs().sum(-1) / 2
    gain = joint.amax(-1).sum(-1) - stop.amax(-1)[:, None]
    return {"tv": float(tv.max()), "negative": int((gain < -1e-12).sum())}


def neural(stack, params, key, level):
    import rtm_repair_memodaydory_siskin as s

    history = torch.tensor(finch.HISTORIES, dtype=robin.DT)
    n = len(history)
    q = torch.full((n,), float(level), dtype=robin.DT)
    history[:, 5] = 2 * history[:, 5] - 1
    treatment = "trained" if key == "coherent" else key

    def step(state, z, depth):
        return robin.step(stack, params, "mid", state, z, q, depth, False, treatment)

    first, *_ = step(robin.start(stack, n, "mid"), history[:, :3], 0)
    state, ans, links, _ = step(first, history[:, 3:], 1)
    logits = s.logits(ans, links, key)
    copy = history[:, 5] > 0
    action = robin.choose(ans, logits, copy)
    force = robin.choose(ans, logits, copy, True)
    answers = [ans.argmax(1)]
    for port in range(3):
        for sign in (-1, 1):
            obs = torch.zeros(n, 3, dtype=robin.DT)
            obs[:, port] = sign
            _, later, _, _ = step(state, obs, 2)
            answers.append(later.argmax(1))
    return torch.stack((action, force, *answers), 1).tolist(), audit(ans, logits)


@torch.no_grad()
def compile_one(device, student):
    if (
        student["device"] != device["seed"]
        or student["device"] != device["fit"]["seed"]
    ):
        raise ValueError("device mismatch")
    stack = robin.a.t.make(student["seed"])
    params = {
        k: [torch.tensor(v, dtype=robin.DT) for v in student["models"][k]["params"]]
        for k in MODES
    }
    conditions, checks = {}, {}
    for q in TEST:
        plans = {"product": kite.device_plan(device["fit"], q, "product")}
        reports = {}
        for key in MODES:
            plans[key], reports[key] = neural(stack, params[key], key, q)
        conditions[str(q)] = plans
        checks[str(q)] = reports
    return {
        "device": device["seed"],
        "seed": student["seed"],
        "conditions": conditions,
        "audit": checks,
    }


if __name__ == "__main__":
    robin.a.t.setup()
    devices, students = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    result = [compile_one(d, s) for d, s in zip(devices, students, strict=True)]
    print(json.dumps(result, sort_keys=True, allow_nan=False))
