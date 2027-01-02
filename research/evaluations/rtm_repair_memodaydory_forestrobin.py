"""FORESTROBIN. Single-mass Dory heads and rounding under repeated evidence."""

import json

import rtm_repair_memodaydory_titspinetail as t
import torch
from rtm_repair_memodaydory_titspinetail import GRID, D, c, pf

SEEDS = range(36901001, 36901013)
TYPES = {
    "fp64": D,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def tiny(w, steps):
    n = len(w)
    q = torch.ones((n, 5, 1, 1), dtype=D)
    v = torch.zeros((n, 5, 1, 8, 1), dtype=D)
    v[:, 0, 0, :, 0] = w
    beta = torch.zeros((n, 5, 1, 8), dtype=D)
    beta[:, 0] = 1
    gate = torch.zeros((n, 5, 8), dtype=D)
    gate[:, 1:] = steps.log()
    return q, q.unsqueeze(2), v, gate, beta


def execute(inputs, dtype):
    return t.a.recurrent(*(x.to(dtype) for x in inputs))


def serial(w, steps, dtype):
    state = w.to(dtype)
    history = [state]
    for update in steps.to(dtype).unbind(1):
        state = state * update
        history.append(state)
    return torch.stack(history, 1).double()


def evaluate(x, truth, wide):
    if wide:
        num = x[..., 1].sum(-1)
        mass = x[..., 0]
        target = truth.reshape(*truth.shape[:2], 4, 2).sum(-1)
    else:
        mass = x
        num = (mass * GRID[:, 3]).sum(-1)
        target = truth
    z = mass.sum(-1)
    valid = torch.isfinite(z) & (z > 0) & torch.isfinite(num)
    safe = torch.where(valid, z, torch.ones_like(z))
    signed = (truth * GRID[:, 3]).sum(-1)
    score = num / safe
    wrong = ((score > 0) != (signed > 0)) & valid
    return {
        "bad": int((~valid).sum()),
        "changed": int(wrong.sum()),
        "last": int(wrong[:, -1].sum()),
        "n": z.numel(),
        "error": float((mass / safe[..., None] - target)[valid].abs().max()),
        "score": float((score - signed)[valid].abs().max()),
    }


def aggregate(rows):
    return {
        k: (max if k in ("score", "error") else sum)(v[k] for v in rows)
        for k in rows[0]
    }


def experiment(rng, edge, mode):
    d, y = pf.controls(512, rng, edge, mode)
    selected, _, mat = pf.fit(d, y)
    n = 1024
    g, a, b = c.sign((n, 3), rng).T
    latent = torch.stack((g, a, b, torch.where(g > 0, a, b)), 1)
    lam = g * 0.5 * torch.where(c.uniform((n,), rng) < 0.75, 1.0, -1.0)
    obs = latent[:, 1:3] + torch.randn((n, 2), generator=rng, dtype=D)
    reports = pf.draw(latent, rng, edge, mode)
    steps, table = t.transitions(mat["learned"], reports)
    out = {}
    for label, dtype in TYPES.items():
        states = {}
        check = {}
        for dirty in (True, False, True, False):
            w = t.prior(-lam if dirty else lam, obs.tanh())
            small = execute(tiny(w, steps), dtype).squeeze(-1)
            if dirty in states:
                assert torch.equal(states[dirty], small)
                continue
            states[dirty] = small
            truth = w[:, None] * table
            truth = truth / truth.sum(-1, keepdim=True)
            views = {
                "tiny": small.double(),
                "wide": execute(t.pack(w, steps), dtype).double(),
                "direct": serial(w, steps, dtype),
            }
            check[dirty] = {
                k: evaluate(v, truth, k == "wide") for k, v in views.items()
            }
        out[label] = {
            k: aggregate([v[k] for v in check.values()]) for k in check[False]
        }
    return {"selected": selected, "results": out}


def wiring(seed, edge):
    rng = torch.Generator().manual_seed(seed)
    return {
        "seed": seed,
        "test": {mode: experiment(rng, edge, mode) for mode in pf.MODES},
    }


def study(seeds=SEEDS):
    wires = [wiring(seed, pf.PAIRS[i % 6]) for i, seed in enumerate(seeds)]
    rows = [v["results"] for w in wires for v in w["test"].values()]
    tab = {
        k: {name: aggregate([z[k][name] for z in rows]) for name in rows[0][k]}
        for k in TYPES
    }
    return {
        "wires": wires,
        "results": tab,
        "restored": True,
        "fp64": tab["fp64"]["tiny"]["error"] < 1e-11,
        "valid": {
            k: not (v["tiny"]["bad"] + v["tiny"]["changed"]) for k, v in tab.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
