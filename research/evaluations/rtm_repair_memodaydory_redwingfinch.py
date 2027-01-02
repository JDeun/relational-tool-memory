"""Matched small-model training, address-conditioned residuals and direct decisions."""

import json
from random import Random

import numpy as np
import rtm_repair_memodaydory_ringhawk as h
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_woodduck import D, expand, n, r

SEEDS = range(46901001, 46901004)
ARMS = ("plain", "early", "middle", "late")


def vec(a):
    return torch.as_tensor(a, dtype=D)


def cases(rng, size, em, env):
    d = h.data(rng, size, h.calibrate(rng, em, env), env)
    q, calls, _ = h.routes(d, "answer")
    x = torch.zeros(size, 9, 8, dtype=D)
    for j, pos in enumerate((0, 3)):
        x[:, pos, j] = 1
        x[:, pos, 2] = vec(d["numeric"][:, j])
        x[:, pos, 3:7] = vec(d["prob"][:, j])
    x[:, -1, :2] = vec(q[:, 0])
    x[:, -1, 2] = vec(d["numeric"][:, 2])
    x[:, -1, 3:5] = vec(q[:, 1])
    x[:, -1, 7] = 1
    z = vec(q[:, 1, :, None] * d["prob"]).reshape(size, 8)
    y = vec(np.column_stack((d["general"], d["target"])))
    return {"x": x, "z": z, "y": y, "info": d, "q": q, "calls": calls}


def forward(net, x, position=-1, write=None):
    for j in range(3):
        if j == position:
            x = torch.cat([x[:, :-1], x[:, -1:] + write[:, None]], 1)
        x = net.layer(x, j)
    return x[:, -1]


def losses(scores, y):
    return F.softplus(-scores * y).mean()


def base(seed, data, multi):
    g, _, net, head = r.init(seed)
    read = torch.stack(
        [head, *([0.15 * r.rand(g, 8), 0.15 * r.rand(g, 8)] if multi else [])], 1
    )
    theta = torch.stack([a.mean(0) for a in net.w[n.K].split(n.WIDTH)])
    params = [
        v
        for k, v in net.w.items()
        if k.startswith(tuple(f"model.layers.{j}." for j in range(3))) and k != n.K
    ] + [read, theta]
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.015)
    sg = torch.Generator().manual_seed(seed + 2000)
    for _ in range(256):
        ix = torch.randint(len(data["x"]), (64,), generator=sg)
        opt.zero_grad(set_to_none=True)
        net.w[n.K] = expand(theta)
        scores = forward(net, data["x"][ix]) @ read
        y = data["y"][ix]
        loss = losses(scores[:, 0], y[:, 0])
        if multi:
            loss = 0.5 * (loss + losses(scores[:, 1:], y[:, 1:]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in params:
        v.requires_grad_(False)
    net.w[n.K] = expand(theta)
    return net, read


def adapters(seed, net, data):
    g = torch.Generator().manual_seed(seed + 3000)
    sg = torch.Generator().manual_seed(seed + 2000)
    write = 0.1 * r.rand(g, 8, 8)
    read = 0.15 * r.rand(g, 8, 2)
    arms = {
        k: [write.clone().requires_grad_(k != "plain"), read.clone().requires_grad_()]
        for k in ARMS
    }
    arms["linear"] = [read.clone().requires_grad_()]
    params = [a for parts in arms.values() for a in parts if a.requires_grad]
    opt = torch.optim.Adam(params, lr=0.03)
    for _ in range(256):
        ix = torch.randint(len(data["x"]), (64,), generator=sg)
        opt.zero_grad(set_to_none=True)
        out = score(net, arms, data["x"][ix], data["z"][ix])
        loss = sum(losses(v, data["y"][ix, 1:]) for v in out.values())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in params:
        v.requires_grad_(False)
    return arms


def score(net, arms, x, z):
    out = {}
    for pos, k in enumerate(ARMS, -1):
        write, read = arms[k]
        out[k] = forward(net, x, pos, z @ write) @ read
    out["linear"] = z @ arms["linear"][0]
    return out


def explicit(data):
    d = data["info"]
    q = data["q"][:, 1]
    hard = np.eye(2)[q.argmax(1)]

    def predict(weights, prob):
        return vec(np.einsum("ij,ijk->ik", weights, prob @ h.p.PAIR))

    return {
        "direct": predict(q, d["prob"]),
        "hard": predict(hard, d["prob"]),
        "pool": predict(q * 0 + 0.5, d["prob"]),
        "ignore": predict(q, d["ignore"]),
        "opposite": predict(q[:, ::-1], d["prob"]),
    }


def classify(v):
    return torch.where(v >= 0, 1, -1)


def evaluate(data, net, head, arms, new, out):
    x, y = data["x"], data["y"]
    ref = forward(net, x) @ head
    outputs = score(net, arms, x, data["z"])
    model = forward(new, x) @ out
    outputs.update(native=model[:, 1:], **explicit(data))
    assert torch.equal(ref, forward(net, x) @ head)

    def good(a):
        return classify(a) == y[:, 1:]

    def metrics(a):
        ok = good(a)
        b = good(outputs["direct"])
        return [
            int(ok.sum()),
            int(ok.all(1).sum()),
            int((ok & ~b).sum()),
            int((b & ~ok).sum()),
        ]

    general = vec((data["q"][:, 0] * data["info"]["ans"]).sum(1))
    return {
        "arms": {k: metrics(a) for k, a in outputs.items()},
        "general": [
            int((classify(v) == y[:, 0]).sum())
            for v in (ref[:, 0], model[:, 0], general)
        ],
        "calls": data["calls"].sum(0).tolist(),
    }


def trial(seed):
    rng = Random(seed)
    em = h.w.learn(rng)["em"]
    data = cases(rng, 2048, em, "reverse")
    net, head = base(seed, data, False)
    new, out = base(seed, data, True)
    arms = adapters(seed, net, data)
    rows = {
        env: evaluate(cases(rng, 256, em, env), net, head, arms, new, out)
        for env in h.p.LAWS
    }
    deleted = {
        k: [
            [
                sum(
                    v["arms"][k][j] - v["arms"]["direct"][j]
                    for e, v in rows.items()
                    if e != held
                )
                for j in (0, 1)
            ]
            for held in rows
        ]
        for k in rows["reverse"]["arms"]
    }
    return {"seed": seed, "rows": rows, "deleted": deleted}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
