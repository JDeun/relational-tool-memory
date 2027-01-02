"""GULLBILL. Recompute only uncertified signs after a prior edit."""

import json

import rtm_repair_memodaydory_forestrobin as f
import torch
from rtm_repair_memodaydory_forestrobin import GRID, D, c, pf, t
from rtm_repair_memodaydory_model import unit

SEEDS = range(37301001, 37301013)
TYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def bound(all_steps, dtype, native):
    one = torch.ones(1, dtype=dtype)
    assert torch.equal(unit(one), one)
    realised = all_steps.log().to(dtype).exp() if native else all_steps.to(dtype)
    assert (realised <= 1).all() and (realised >= 0).all()
    rho = (realised.double() / all_steps - 1).abs().amax((0, 2))
    info = torch.finfo(dtype)
    u = info.eps / 2
    h = info.tiny * info.eps
    rel = [u]
    bias = [h]
    for p in rho.tolist():
        rel.append((1 + rel[-1]) * (1 + p) * (1 + u) - 1)
        bias.append(bias[-1] * (1 + u) + h)
    assert rel[-1] < 1
    return torch.tensor(rel, dtype=D), torch.tensor(bias, dtype=D)


def assess(w, steps, table, all_steps, dtype, native):
    r, b = bound(all_steps, dtype, native)
    if native:
        state = f.execute(f.tiny(w, steps), dtype).squeeze(-1).double()
    else:
        state = f.serial(w, steps, dtype)
    z = state.sum(-1)
    s = (state * GRID[:, 3]).sum(-1)
    redo = (1 - r) * s.abs() <= r * z + 8 * b + 1e-12
    indices, points = redo.nonzero(as_tuple=True)
    sign = s > 0
    replay = w[indices] * table[indices, points]
    sign[indices, points] = (replay * GRID[:, 3]).sum(-1) > 0
    target = w[:, None] * table
    reference = (target * GRID[:, 3]).sum(-1) > 0
    excess = (state - target).abs() - (target * r[None, :, None] + b[None, :, None])
    return {
        "n": redo.numel(),
        "raw": int(((s > 0) != reference).sum()),
        "redo": int(redo.sum()),
        "last": int(redo[:, -1].sum()),
        "recheck": int(redo.reshape(2, -1, 5).any(0).sum()),
        "miss": int((sign != reference).sum()),
        "violate": int((excess > 0).sum()),
        "rel": float(r[-1]),
    }


def trial(rng, edge, mode):
    matrix = pf.fit(*pf.controls(512, rng, edge, mode))[2]["learned"]
    all_steps, _ = t.transitions(matrix, pf.r.ROWS)
    n = 1024
    g, a, b = c.sign((n, 3), rng).T
    latent = torch.stack((g, a, b, torch.where(g > 0, a, b)), 1)
    reports = pf.draw(latent, rng, edge, mode)
    lam = g * 0.5 * torch.where(c.uniform((n,), rng) < 0.75, 1.0, -1.0)
    sigma = 1.25
    x = (latent[:, 1:3] + sigma * torch.randn((n, 2), generator=rng, dtype=D)) / (
        sigma**2
    )
    w = t.prior(torch.cat((-lam, lam)), x.tanh().repeat(2, 1))
    steps, table = t.transitions(matrix, reports.repeat(2, 1))
    return {
        key + "_" + name: assess(w, steps, table, all_steps, dtype, native)
        for key, dtype in TYPES.items()
        for name, native in (("tiny", True), ("direct", False))
    }


def wire(seed, edge):
    g = torch.Generator().manual_seed(seed)
    return {"seed": seed, "test": {m: trial(g, edge, m) for m in pf.MODES}}


def study(seeds=SEEDS):
    wires = [wire(s, pf.PAIRS[i % 6]) for i, s in enumerate(seeds)]
    rows = [x for w in wires for x in w["test"].values()]
    tab = {
        k: {j: (max if j == "rel" else sum)(v[k][j] for v in rows) for j in rows[0][k]}
        for k in rows[0]
    }
    return {
        "wires": wires,
        "test": tab,
        "valid": all(not (v["miss"] + v["violate"]) for v in tab.values()),
        "efficient": all(10 * v["redo"] < v["n"] for v in tab.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
