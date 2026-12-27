"""Chronological shared relation writes with only raw tool and calibration inputs."""

import json
from random import Random

import numpy as np
import rtm_repair_memodaydory_redwingfinch as d
import rtm_repair_memodaydory_tawnyeagle as h
import torch
from rtm_repair_memodaydory_redwingfinch import D, classify, forward, losses, r, vec

SEEDS = range(47501001, 47501004)
TRAIN = ((0.75, 0.0), (0.25, 0.0), (0.75, 0.75), (0.5, 0.25))
NAMES = ("early", "middle", "late")


def tokens(rows, c, law, numeric):
    size = len(rows)
    x = torch.zeros(size, 9, 8, dtype=D)
    x[:, :6, :2] = vec(h.normalize(rows))
    x[:, [1, 4, 5], 2] = vec(c)
    x[:, :6, 3] = torch.arange(6, dtype=D) / 5
    x[:, :6, 4] = vec(numeric[:, :6])
    x[:, 0, 5] = 1
    x[:, 3, 6] = 1
    x[:, 6, :2] = vec([2 * law[0] - 1, law[1]])
    x[:, 6, 7] = -1
    x[:, 8, 4] = vec(numeric[:, 6])
    x[:, 8, 5] = vec(numeric[:, 7])
    x[:, 8, 6] = 1 - x[:, 8, 5]
    x[:, 8, 7] = 1
    return x


def memory(x):
    seq = x[:, :6, :2].transpose(1, 2)
    probe = x[:, [1, 4, 5], 2]
    a = seq[:, :, :, None] * probe[:, None, None, :]
    weight = x[:, 6, :2]
    axis = torch.stack((weight[:, 0], 1 - weight[:, 1], 1 - weight[:, 1]), 1)
    return torch.cat([a, a * axis[:, None, None, :]], 3).reshape(len(x), 2, 36)


def make(rng, law, n, test):
    prior = h.infer(rng, law)
    rows, c, y, _, _ = h.sample(rng, law, n)
    numeric = np.array(
        [[rng.uniform(-1, 1) for _ in range(7)] + [rng.randrange(2)] for _ in range(n)]
    )
    general = np.where(
        numeric[np.arange(n), 3 * (1 - numeric[:, 7].astype(int))] > numeric[:, 6],
        1,
        -1,
    )
    x = tokens(rows, c, prior, numeric)
    data = {"x": x, "y": vec(np.column_stack((general, y)))}
    if test:
        j, _ = h.compute(rows)
        old = rows[:, ::-1].copy()
        rev, _ = h.compute(old)
        post = h.calibrate(c, prior)
        last = h.normalize(rows)[:, -1]
        data["controls"] = {
            "filter": vec(h.read(j, post)[0]),
            "reverse_time": vec(h.read(rev, post)[0]),
            "last": vec(h.sign(last * (2 * post[:, 0:1] - 1))),
            "wrong": vec(h.read(j, h.calibrate(h.flip(c), prior))[0]),
        }
    return data


def read(net, x, theta, audit=False):
    z = memory(x)
    root = forward(net, x)
    ans = {
        "plain": root @ theta["plain"][0],
        "linear": z @ theta["linear"][0],
        "output": root @ theta["output"][0] + z @ theta["output"][1],
    }
    states = []
    for i, name in enumerate(NAMES):
        w, head = theta[name]
        write = (z @ w).flatten(1)
        state = forward(net, x, i, write)
        ans[name] = state @ head
        if audit:
            ans[name + "_neg"] = forward(net, x, i, -write) @ head
            ans[name + "_off"] = root @ head
            states.append(torch.cat((write, state), 1))
    return ans, states


def fit(seed, net, data):
    gen = torch.Generator().manual_seed(seed + 3000)
    sg = torch.Generator().manual_seed(seed + 2000)
    write = 0.04 * r.rand(gen, 36, 4)
    head = 0.15 * r.rand(gen, 8, 2)
    linear = 0.04 * r.rand(gen, 36)
    arms = {k: [write.clone(), head.clone()] for k in NAMES}
    arms.update(
        plain=[head.clone()],
        linear=[linear.clone()],
        output=[head.clone(), linear.clone()],
    )
    params = [v.requires_grad_() for a in arms.values() for v in a]
    opt = torch.optim.Adam(params, lr=0.02)
    for _ in range(256):
        ix = torch.randint(len(data["x"]), (64,), generator=sg)
        opt.zero_grad(set_to_none=True)
        scores, _ = read(net, data["x"][ix], arms)
        loss = sum(losses(v, data["y"][ix, 1:]) for v in scores.values())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    for v in params:
        v.requires_grad_(False)
    return arms


def flip(x):
    y = x.clone()
    y[:, 1, 2] *= -1
    return y


def evaluate(data, model, arms, native):
    net, head = model
    new, out = native
    x = data["x"]
    y = data["y"]
    orig = forward(net, x) @ head

    def process(u):
        ans, states = read(net, u, arms, True)
        main = forward(new, u)
        joint = main @ out
        states.append(main)
        ans["joint"] = joint[:, 1:]
        return {k: classify(v) for k, v in ans.items()}, states, joint[:, 0]

    old = flip(x)
    saved = old.clone()
    before, a, _ = process(old)
    ledger = {k: v.clone() for k, v in before.items()}
    clean = flip(old)
    after, b, current = process(clean)
    for v, ref, ss in ((flip(clean), before, a), (flip(flip(clean)), after, b)):
        check, restored, _ = process(v)
        assert all(torch.equal(u, w) for u, w in zip(ss, restored, strict=True))
        assert all(torch.equal(pred, check[k]) for k, pred in ref.items())
    assert torch.equal(saved, old) and all(
        torch.equal(before[k], v) for k, v in ledger.items()
    )
    assert torch.equal(forward(net, x) @ head, orig)
    controls = data["controls"]
    before["filter"] = controls["wrong"]
    after.update(controls)
    target = y[:, 1:]
    ref = after["filter"] == target

    def counts(k, v):
        hit = v == target
        result = [
            int(hit.sum()),
            int(hit.all(1).sum()),
            int((hit & ~ref).sum()),
            int((~hit & ref).sum()),
        ]
        if k in before:
            prior = before[k] == target
            result.extend([int((hit & ~prior).sum()), int((prior & ~hit).sum())])
        return result

    return {
        "arms": {k: counts(k, v) for k, v in after.items()},
        "general": [int((classify(z) == y[:, 0]).sum()) for z in (orig[:, 0], current)],
        "state": [int((u != v).any(1).sum()) for u, v in zip(a, b, strict=True)],
    }


def trial(seed):
    rng = Random(seed)
    parts = [make(rng, law, 512, False) for law in TRAIN]
    train = {k: torch.cat([a[k] for a in parts], 0) for k in ("x", "y")}
    model = d.base(seed, train, False)
    native = d.base(seed, train, True)
    arms = fit(seed, model[0], train)
    env = {
        k: evaluate(make(rng, law, 256, True), model, arms, native)
        for k, law in h.LAWS.items()
    }
    deleted = {
        k: [
            [
                sum(
                    t["arms"][k][j] - t["arms"]["filter"][j]
                    for e, t in env.items()
                    if e != omit
                )
                for j in (0, 1)
            ]
            for omit in env
        ]
        for k in (*NAMES, "joint", "linear", "output")
    }
    return {"seed": seed, "env": env, "deleted": deleted}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
