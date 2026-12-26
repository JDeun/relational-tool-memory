"""LYRA. Keep three learned signs in independent layer-zero memory heads."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_mizar as m
import torch
from rtm_repair_memodaydory_mizar import u
from rtm_repair_memodaydory_umbra import g

DIMS = {"matrix": 24, "output": 33, "nonlinear": 41, "linear": 4}


def signs(ids):
    return 2 * ((ids[:, None] >> torch.arange(3)) & 1).double() - 1


def factors(t):
    return t[:9].reshape(3, 3, 1) * t[9:15].reshape(3, 1, 2)


def write(mem, signal, t):
    base = mem.previous.state
    return torch.cat(
        [base[:, :3] + signal[:, :, None, None] * factors(t), base[:, 3:]], dim=1
    )


def correct(mem, state, old_id, mask, t):
    # Recreate only the affected heads relative to the untouched prefix.
    # This avoids accumulating floating-point drift across repeated edits.
    if not 0 <= mask < 8:
        raise ValueError("not a three-bit update")
    updated = old_id ^ mask
    left = t[:9].reshape(3, 3, 1)
    right = t[9:15].reshape(3, 1, 2)
    for j in range(3):
        if mask >> j & 1:
            sign = 2 * ((updated >> j) & 1).double() - 1
            state[:, j] = mem.previous.state[:, j] + sign[:, None, None] * (
                left[j] * right[j]
            )
    return updated


def decode(net, mem, state, t, literal=False):
    if literal:
        h = g.cache.finish(net, g.cache.Cache(mem.previous.tail, state), mem.slot)
        out = net.layer(h[:, None], 1)[:, 0]
    else:
        raw = mem.offset + (state * mem.direction[..., None]).sum(-2)
        out = g.end(net, mem, raw)
    return torch.sigmoid(out @ t[-9:-1] + t[-1])


def compute(ctx, x, t, key):
    net, mem = ctx
    if key == "linear":
        return (x @ t[:3] + t[-1]).sigmoid()
    if key == "nonlinear":
        hidden = (x @ t[:24].view(3, 8) + t[24:32]).tanh()
        return (hidden @ t[-9:-1] + t[-1]).sigmoid()
    if key in ("output", "exact"):
        base = mem.previous.state
        raw = mem.offset + (base * mem.direction[..., None]).sum(-2)
        if key == "exact":
            # Project the update directly. Never form the modified matrix.
            coef = (mem.direction[:, :3] * t[:9].view(3, 3)).sum(-1) * x
            extra = coef[:, :, None] * t[9:15].view(3, 2)
            raw = torch.cat([raw[:, :3] + extra, raw[:, 3:]], dim=1)
        hidden = g.end(net, mem, raw)
        if key == "output":
            hidden = hidden + (x @ t[:24].view(3, 8)).tanh()
        return (hidden @ t[-9:-1] + t[-1]).sigmoid()
    signal = {"matrix": x, "literal": x, "reverse": -x, "remove": torch.zeros_like(x)}[
        key
    ]
    return decode(net, mem, write(mem, signal, t), t, key == "literal")


def target(data):
    mass = torch.tensor(data["counts"], dtype=u.DT) + 8
    hits = torch.tensor(data["hits"], dtype=u.DT)
    return (hits / 8 + 8 * 0.86) / mass, mass / mass.sum()


def fit(ctx, x, seed, key, truth, mass):
    rng = torch.Generator().manual_seed(100 * seed + 68)
    t = (0.25 * torch.randn(DIMS[key], dtype=u.DT, generator=rng)).requires_grad_()
    opt = torch.optim.Adam([t], lr=0.025, foreach=False)
    for _ in range(192):
        opt.zero_grad(set_to_none=True)
        diff = 0.74 + 0.24 * compute(ctx, x, t, key) - truth
        loss = mass @ diff.square()
        loss.backward()
        opt.step()
    g.require(bool(t.isfinite().all()), "nonfinite parameters")
    return t.detach().tolist()


def train(model):
    seed, n = model["seed"], model["n"]
    data = model["methods"]["learned"]
    freq, hits = m.counts(seed, n)
    replay = m.summarize(freq, hits, tuple(data["masks"]))
    if any(v != data[k] for k, v in replay.items()):
        raise ArithmeticError("training sample changed")
    x = signs(torch.arange(8))
    ctx = u.context(seed, x)
    truth, mass = target(data)
    weights = {k: fit(ctx, x, seed, k, truth, mass) for k in DIMS}
    return {
        "seed": seed,
        "n": n,
        "masks": data["masks"],
        "direct": data["beliefs"],
        "weights": weights,
    }


def study(path):
    models = json.loads(Path(path).read_text())
    if tuple((item["seed"], item["n"]) for item in models) != m.TASKS:
        raise ArithmeticError("seed order")
    return [train(item) for item in models]


if __name__ == "__main__":
    u.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
