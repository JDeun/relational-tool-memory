"""Same task batches, projections and tiny-model initialization under three curricula."""

import json
from random import Random

import rtm_repair_memodaydory_goldenpipit as g
import torch
from rtm_repair_memodaydory_redwingfinch import classify, expand, forward, losses, n, r

SEEDS = range(47701001, 47701003)
LAWS = ((13 / 16, 1 / 8), (3 / 16, 1 / 8), (11 / 16, 7 / 8), (0.5, 3 / 8))
MODES = ("freeze", "continue", "alternate")


def order(mode):
    if mode == "alternate":
        return [(i, j) for j in range(128) for i in (0, 1)]
    return [(i, j) for i in (0, 1) for j in range(128)]


def init(seed):
    gen, _, net, head = r.init(seed)
    theta = torch.stack([a.mean(0) for a in net.w[n.K].split(n.WIDTH)])
    main = [
        v
        for k, v in net.w.items()
        if k.startswith(tuple(f"model.layers.{j}." for j in range(3))) and k != n.K
    ] + [head, theta]
    return net, head, theta, main, 0.04 * r.rand(gen, 36, 4), 0.15 * r.rand(gen, 8, 2)


def fit(seed, data, idx, mode):
    net, head, theta, main, write, out = init(seed)
    params = main + [write, out]
    for a in params:
        a.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.015)
    for task, j in order(mode):
        opt.zero_grad(set_to_none=True)
        if task and j == 0 and mode == "freeze":
            for v in main:
                v.requires_grad_(False)
        net.w[n.K] = expand(theta)
        ids = idx[task, j]
        x = data["x"][ids]
        y = data["y"][ids]
        if task:
            delta = (g.memory(x) @ write).flatten(1)
            loss = losses(forward(net, x, 1, delta) @ out, y[:, 1:])
        else:
            loss = losses(forward(net, x) @ head, y[:, 0])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in params:
        v.requires_grad_(False)
    net.w[n.K] = expand(theta)
    return net, head, write, out


def direct(seed, data, idx):
    gen = torch.Generator().manual_seed(seed + 4000)
    w = (0.04 * r.rand(gen, 36)).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.015)
    for ids in idx[1]:
        opt.zero_grad(set_to_none=True)
        loss = losses(g.memory(data["x"][ids]) @ w, data["y"][ids, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w], 1.0)
        opt.step()
    return w.detach()


def evaluate(data, models, w):
    x = data["x"]
    y = data["y"]
    z = g.memory(x)
    ref = data["controls"]["filter"]
    truth = y[:, 1:]
    arms = {"filter": ref, "last": data["controls"]["last"], "linear": classify(z @ w)}
    general = {}
    for k, (net, head, write, out) in models.items():
        v = (z @ write).flatten(1)
        base = forward(net, x)
        general[k] = int((classify(base @ head) == y[:, 0]).sum())
        arms[k] = classify(forward(net, x, 1, v) @ out)
        arms[k + "_off"] = classify(base @ out)
        arms[k + "_neg"] = classify(forward(net, x, 1, -v) @ out)

    def stat(pred):
        ok = pred == truth
        b = ref == truth
        return [
            int(ok.sum()),
            int(ok.all(1).sum()),
            int((ok & ~b).sum()),
            int((b & ~ok).sum()),
        ]

    return {"general": general, "arms": {k: stat(v) for k, v in arms.items()}}


def trial(seed):
    rng = Random(seed)
    parts = [g.make(rng, law, 256, False) for law in LAWS]
    train = {k: torch.cat([part[k] for part in parts]) for k in ("x", "y")}
    idx = torch.randint(
        len(train["x"]),
        (2, 128, 64),
        generator=torch.Generator().manual_seed(seed + 2000),
    )
    models = {m: fit(seed, train, idx, m) for m in MODES}
    w = direct(seed, train, idx)
    env = {
        k: evaluate(g.make(rng, law, 192, True), models, w)
        for k, law in g.h.LAWS.items()
    }
    deleted = {
        k: [
            [
                sum(
                    d["arms"][k][i] - d["arms"]["filter"][i]
                    for e, d in env.items()
                    if e != omit
                )
                for i in (0, 1)
            ]
            for omit in env
        ]
        for k in MODES
    }
    return {"seed": seed, "env": env, "deleted": deleted}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
