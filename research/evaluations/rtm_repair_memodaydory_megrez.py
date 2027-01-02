"""MEGREZ. Learn one rank-one memory entry per source, plus a verification head."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_bellatrix as b
import torch
from rtm_repair_memodaydory_bellatrix import g, u

DIMS = {"matrix": 53, "linear": 16, "nonlinear": 82, "output": 74}
SLOTS = 5


def features(ids):
    words = ids[:, None] // SLOTS
    bits = ((words >> torch.arange(2, -1, -1)) & 1).to(u.DT)
    extra = (ids[:, None] % SLOTS == torch.arange(1, SLOTS)).to(u.DT)
    return torch.cat((2 * bits - 1, extra), 1)


def factors(t):
    return t[:21].reshape(7, 3), t[21:35].reshape(7, 2)


def write(mem, x, t):
    left, right = factors(t)
    update = left[:, :, None] * right[:, None, :]
    last = (x[:, 3:] @ update[3:].reshape(4, 6)).reshape(-1, 1, 3, 2)
    first = x[:, :3, None, None] * update[:3]
    return mem.previous.state + torch.cat((first, last), 1)


def alter(x, key):
    if key == "remove":
        return torch.zeros_like(x)
    if key == "reverse":
        return -x
    if key == "drop":
        return torch.cat((x[:, :3], torch.zeros_like(x[:, 3:])), 1)
    if key == "flip":
        return x[:, [0, 1, 2, 4, 3, 6, 5]]
    if key not in ("literal", "matrix"):
        raise ValueError("unknown intervention")
    return x


def predict(ctx, x, t, key):
    if key == "linear":
        return (x @ t[:14].view(7, 2) + t[-2:]).sigmoid()
    if key == "nonlinear":
        return b.head((x @ t[:56].view(7, 8) + t[56:64]).tanh(), t)
    net, mem = ctx
    if key in ("exact", "output"):
        raw = mem.offset + (mem.previous.state * mem.direction[..., None]).sum(-2)
        if key == "output":
            return b.head(g.end(net, mem, raw) + (x @ t[:56].view(7, 8)).tanh(), t)
        # Project directly without storing any updated recurrent matrices.
        left, right = factors(t)
        direction = mem.direction[:, [0, 1, 2, 3, 3, 3, 3]]
        coef = (direction * left).sum(-1) * x
        effect = torch.cat(
            (coef[:, :3, None] * right[:3], (coef[:, 3:] @ right[3:])[:, None]), 1
        )
        return b.head(g.end(net, mem, raw + effect), t)
    return b.decode(ctx, write(mem, alter(x, key), t), t, literal=key == "literal")


def supervision(data):
    freq = torch.tensor(data["counts"], dtype=u.DT)
    hits = torch.tensor(data["hits"], dtype=u.DT).T
    if not torch.equal(
        freq.view(8, 5)[:, 0], freq.view(8, 5)[:, 1:3].sum(1)
    ) or not torch.equal(freq.view(8, 5)[:, 0], freq.view(8, 5)[:, 3:5].sum(1)):
        raise ValueError("unpaired counts")
    table = ((hits / 32 + 8 * 0.86) / (freq[:, None] + 8) - 0.74) / 0.24
    return hits / 32 / freq[:, None].clamp_min(1), freq / freq.sum(), table.clamp(0, 1)


def train(seed, ctx, x, key, targets, mass):
    rng = torch.Generator().manual_seed(101 * seed + 17)
    t = (0.25 * torch.randn(DIMS[key], dtype=u.DT, generator=rng)).requires_grad_()
    opt = torch.optim.Adam([t], lr=0.025, foreach=False)
    for _ in range(256):
        opt.zero_grad(set_to_none=True)
        err = 0.74 + 0.24 * predict(ctx, x, t, key) - targets
        loss = mass @ err.square().mean(1)
        loss.backward()
        opt.step()
    g.require(bool(t.isfinite().all()), "diverged")
    return t.detach().tolist()


def learn(data):
    seed = data["seed"]
    targets, mass, table = supervision(data)
    x = features(torch.arange(40))
    ctx = u.context(seed, x)
    return {
        "seed": seed,
        "counts": data["counts"],
        "table": table.tolist(),
        "weights": {k: train(seed, ctx, x, k, targets, mass) for k in DIMS},
    }


if __name__ == "__main__":
    u.setup()
    print(
        json.dumps(
            [learn(row) for row in json.loads(Path(sys.argv[1]).read_text())],
            sort_keys=True,
            allow_nan=False,
        )
    )
