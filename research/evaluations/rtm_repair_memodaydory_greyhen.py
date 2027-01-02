"""Train a miniature two-layer Dory2 reader before adapting it to reliability."""

import json

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

D = torch.float64
SEEDS = range(38701001, 38701007)


def rand(g, *shape):
    return torch.randn(*shape, generator=g, dtype=D)


def coins(g, *shape):
    return torch.randint(2, shape, generator=g)


def init(seed):
    g = torch.Generator().manual_seed(seed + 1000)
    axis = torch.linalg.qr(rand(g, 6, 4)).Q.T.reshape(2, 2, 6)
    cfg, w, _ = fixture(seed, rows=1, length=1)
    net = Dory(cfg, w, recurrent)
    return g, axis, net, rand(g, 8) * 0.15


def question(s):
    return torch.stack(
        (-torch.ones_like(s), s * 2 - 1, *([torch.zeros_like(s)] * 6)), 1
    ).to(D)


def latest(x, q):
    idx = torch.arange(3)
    return ((x[:, :3, 1] == (q * 2 - 1)[:, None]) * idx).max(1).values


def label(x, q, y):
    return y[torch.arange(len(q)), latest(x, q)]


def streams(g, axis, n, noise=0.35):
    i, j, q = coins(g, 3, n)
    s = torch.stack((i, 1 - i, j), 1)
    y = (coins(g, n, 3) * 2 - 1).to(D)
    x = torch.ones(n, 4, 8, dtype=D)
    x[:, :3, 1] = s * 2 - 1
    x[:, :3, 2:] = (
        axis[s, 0] * y[:, :, None]
        + axis[s, 1] * rand(g, n, 3, 1)
        + noise * rand(g, n, 3, 6)
    )
    x[:, 3] = question(q)
    return x, q, y


def scores(net, head, x):
    return net.layer(net.layer(x, 0)[:, -1:], 1)[:, 0] @ head


def selected(x, q):
    return x[torch.arange(len(x)), latest(x, q), 2:]


def ridge(x, q, y):
    b = selected(x, q)
    return torch.stack(
        [
            torch.linalg.solve(z.T @ z + torch.eye(6, dtype=D), z.T @ y[q == i])
            for i in range(2)
            for z in [b[q == i]]
        ]
    )


def train(g, axis, net, head):
    x, q, y = streams(g, axis, 2048)
    target = label(x, q, y)
    weights = [
        v
        for k, v in net.w.items()
        if k.startswith(("model.layers.0.", "model.layers.1."))
    ] + [head]
    for v in weights:
        v.requires_grad_(True)
    opt = torch.optim.Adam(weights, lr=0.025)
    for _ in range(128):
        ids = torch.randint(len(x), (64,), generator=g)
        opt.zero_grad(set_to_none=True)
        loss = F.softplus(-scores(net, head, x[ids]) * target[ids]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 2.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in weights:
        v.requires_grad_(False)
    return ridge(x, q, target)


def experiment(seed):
    g, axis, net, head = init(seed)
    _, _, weak, random_head = init(seed)
    linear = train(g, axis, net, head)
    rows = {}
    for tag, noise in (("usual", 0.35), ("hard", 0.85)):
        x, q, y = streams(g, axis, 1024, noise)
        target = label(x, q, y)
        swap = x.clone()
        swap[:, -1] = question(1 - q)
        erase = x.clone()
        erase[:, 2] = 0.0
        last = latest(x, q) == 2
        arms = {
            "random": scores(weak, random_head, x),
            "reader": scores(net, head, x),
            "swap": scores(net, head, swap),
            "erase": scores(net, head, erase),
            "direct": (selected(x, q) * linear[q]).sum(1),
        }
        row = {"updated": int(last.sum())}
        for name, pred in arms.items():
            hit = (pred > 0) == (target > 0)
            row[name] = [int(hit.sum()), int(hit[last].sum()), int(hit[~last].sum())]
        rows[tag] = row
    r = rows["usual"]
    return dict(
        seed=seed,
        ok=r["reader"][0] >= 768 and r["reader"][0] - r["swap"][0] >= 103,
        **rows,
    )


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    rows = [experiment(s) for s in seeds]
    return {"rows": rows, "passed": sum(r["ok"] for r in rows)}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
