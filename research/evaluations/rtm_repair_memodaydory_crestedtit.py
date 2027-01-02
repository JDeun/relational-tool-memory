"""CRESTEDTIT. When can a repeated contrast read avoid a full MLP down projection?"""

import json

import rtm_repair_memodaydory_albatross as a
import torch

RANKS = (1, 2, 4, 8)
KEY = "model.layers.1."


def cost(r, active=True):
    if not active:
        return {"raw": 16 * r, "fused": 16 * r, "setup": 0, "threshold": None}
    raw = 2 * (8 * 13 + 13 * 8 + 8 * r)
    fused = 2 * (8 * 13 + 13 * r + 8 * r)
    setup = 2 * 13 * 8 * r
    return {
        "raw": raw,
        "fused": fused,
        "setup": setup,
        "threshold": setup // (raw - fused) + 1 if raw > fused else None,
    }


def project(x, w):
    return torch.einsum("btd,tdr->btr", x, w)


def compare(net, h, w, sign, alpha):
    z = h * sign
    out = z + alpha * (net.layer(z, 1) - z)
    exact = project(out, w).prod(1).sum(-1)
    direct = project(h, w) * sign
    if alpha:
        packed = net.w[KEY + "mixer.down_proj.weight"].T @ w
        u = net.norm(h) * net.w[KEY + "norm.weight"]
        mid = net.linear(KEY + "mixer.up_proj", u)
        direct += alpha * project((mid * sign).relu().square(), packed)
    score = direct.prod(1).sum(-1)
    return float((exact - score).abs().max()), int(((exact > 0) != (score > 0)).sum())


def wire(seed):
    cfg, weights, _ = a.fixture(seed, rows=1, length=2)
    net = a.Dory(cfg, weights, a.recurrent)
    rng = torch.Generator().manual_seed(seed + 100)
    z = torch.randn((512, 2, 8), dtype=a.D, generator=rng)
    h = net.layer(z, 0)
    error = 0.0
    flips = 0
    for rank in RANKS:
        w = torch.randn((2, 8, rank), dtype=a.D, generator=rng)
        for direction in (-1, 1):
            sign = torch.tensor([1.0, direction], dtype=a.D).reshape(1, 2, 1)
            for alpha in (0.0, 0.25, 1.0):
                delta, bad = compare(net, h, w, sign, alpha)
                error = max(error, delta)
                flips += bad
    return {"seed": seed, "error": error, "flips": flips}


def study():
    rows = [wire(base + i) for base in (38301001, 38401001) for i in range(12)]
    return {
        "wires": rows,
        "zero": [cost(r, False) for r in RANKS],
        "active": [cost(r) for r in RANKS],
        "passed": all(w["error"] <= 1e-10 and not w["flips"] for w in rows),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
