"""Explicit hold when a corrupted event eliminates every complete explanation."""

import json

import numpy as np
import rtm_repair_memodaydory_oatfinch as m
import torch
from rtm_repair_memodaydory_oatfinch import k, s

SEEDS = range(58601001, 58601002)


def support(fields):
    n, _, scan, _, base, y = fields
    linear = int((base[0] ^ base[1:]) @ (1 << np.arange(n)))
    residual = y ^ base[0] ^ (s.sizes(n)[scan & linear] & 1)
    code = s.m.encode(s.m.atoms(n), scan.tolist())
    target = int(residual @ (1 << np.arange(8)))
    return tuple(p for p in s.m.propose(code, s.m.index(code), target) if p != (0, 0))


def edit(fields, rev):
    y = fields[-1].copy()
    y[0] ^= 1 - rev % 2
    return (*fields[:-1], y)


def record(net, pack, params, j):
    cache, ev, x, z = pack
    w, u, *_ = params
    write = torch.cat([ev @ w, (x @ u)[:, None]], 1)
    h = cache[j] + write
    for i in range(j + 1, 3):
        h = net.layer(h, i)
    post = k.weights(net, pack, torch.arange(len(x)), ("early", "middle")[j], params)
    assert torch.equal(
        torch.softmax(2 * torch.tanh((h[:, -1] @ params[2] + params[3]) / 2), 1), post
    )
    joint = np.einsum("ni,niajk->najk", post.numpy(), z)
    return (
        write.numpy(),
        h.numpy(),
        joint / joint[:, 0].sum((1, 2))[:, None, None, None],
    )


def snapshot(system, fields, rev):
    net, models, scale = system
    states = [None] * len(fields)
    data = []
    meta = []
    for i, orig in enumerate(fields):
        f = edit(orig, rev)
        rules = support(f)
        if not rules:
            continue
        z, arms, aux = s.analyze(f)
        data.append(k.features(f, z, aux))
        meta.append((i, rules, arms["mix"]))
    if not data:
        return states
    pack, _ = k.prep(net, data, scale)
    rows = {
        name: record(net, pack, models[name], j)
        for j, name in enumerate(("early", "middle"))
    }
    for i, (index, rules, ref) in enumerate(meta):
        info = {}
        for name in ("mix", "early", "middle"):
            if name == "mix":
                w, h, z = b"", b"", ref
            else:
                write, hidden, joint = rows[name]
                w, h, z = write[i].tobytes(), hidden[i].tobytes(), joint[i]
            one, both = s.h.decisions(z[0].sum(0))
            info[name] = (
                w,
                h,
                z.tobytes(),
                s.h.plan(z).tobytes(),
                one.tobytes(),
                int(both),
            )
        states[index] = (rules, info)
    return states


def compare(system, samples):
    fields, keys = zip(*samples, strict=True)
    old, new, undo, redo = [snapshot(system, fields, r) for r in range(4)]
    assert old == undo and new == redo and None not in new
    counts = {name: np.zeros(8, int) for name in ("early", "middle", "mix")}
    hold = 0
    for a, b, key in zip(old, new, keys, strict=True):
        if a is None:
            hold += 1
            continue
        assert not set(a[0]) & set(b[0])
        for name, value in counts.items():
            p, q = a[1][name], b[1][name]
            value[:6] += np.array([i != j for i, j in zip(p, q, strict=True)])
            value[6:] += [
                int(p[-1] != key[0] == q[-1]),
                int(p[-1] == key[0] != q[-1]),
            ]
    return {
        "hold": hold,
        "restored": len(samples),
        "changes": {k: v.tolist() for k, v in counts.items()},
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)

    def trial(seed):
        rng = np.random.default_rng(seed)
        system, gen = m.fit(seed, rng)
        return {
            "seed": seed,
            "general": gen,
            "env": [
                compare(system, [s.scene(rng, e) for _ in range(32)]) for e in s.TEST
            ],
        }

    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
