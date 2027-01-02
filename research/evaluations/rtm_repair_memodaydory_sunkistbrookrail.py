"""Test the location of memory interaction inside a small shared answer network."""

import json

import numpy as np
import rtm_repair_memodaydory_springislewren as m
import torch
from rtm_repair_memodaydory_springislewren import a, b, f, fit, lut, q, x

SEEDS = range(287101001, 287101009)


def logits(u, delta, w, early):
    t = (u[..., None] - 0.25) * w[0] + w[2]
    r = delta[..., None] * w[1]
    h = torch.tanh(t + r) if early else torch.tanh(t) + torch.tanh(r)
    return torch.log(u.clamp_min(1e-12)) + h @ w[3]


def empty(v):
    prior = m.marginal(m.initial())
    return x.decode(prior, v.mask, v.row[3]).ravel() @ v.pack[2]


@torch.enable_grad()
def learn(first, coef, n=8):
    samples = []
    for i in range(n):
        seed = first + i
        for k in range(8):
            events = x.release(
                seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k)
            )
            path = m.live(events, k % 2, coef, "memory")
            pairs = [(empty(v), v.predictions["memory"]) for v in path]
            m.own.grade([[(v.row, v.predictions) for v in path]])
            samples.extend(
                (u, d, v.row[4].index(v.row[1].checked))
                for (u, d), v in zip(pairs, path, strict=True)
            )
    u, d, y = [torch.from_numpy(np.stack(z)) for z in zip(*samples, strict=True)]
    init = torch.from_numpy(a.stream(first, 117, 0).normal(size=(4, 8)) * 0.25)
    out = []
    for early in (True, False):
        w = init.clone().requires_grad_()
        opt = torch.optim.Adam([w], lr=0.04)
        for _ in range(48):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(logits(u, d - u, w, early), y)
            loss.backward()
            opt.step()
        out.append(w.detach())
    return out


def infer(u, d, heads):
    t = torch.from_numpy(u)
    delta = torch.from_numpy(d - u)
    return {
        key: logits(t, z, heads[i], i == 0).softmax(-1).numpy()
        for key, z, i in (
            ("joint", delta, 0),
            ("late", delta, 1),
            ("off", delta * 0, 0),
            ("invert", -delta, 0),
        )
    }


def restore(path, coef, pivot, heads):
    ref = [(v.after, v.predictions["joint"].tobytes()) for v in path]

    def scan(omit):
        steps = m.replay(path, coef, omit)
        return [
            (state, infer(empty(v), d, heads)["joint"].tobytes())
            for v, (state, d) in zip(path, steps, strict=True)
        ]

    broken = scan(pivot)
    assert scan(None) == ref and scan(pivot) == broken and scan(None) == ref
    return sum(p != b for (_, p), (_, b) in zip(ref, broken, strict=True))


def run(seed, k, kind, interrupt, weights, model, bank, models, heads):
    events = m.release(seed, k, kind, interrupt, x.truth(seed, k))
    path = m.live(events, k % 2, models[1], "memory")
    for v in path:
        m.controls(v, m.evidence(v.prior, v.mask, v.row)[1], weights, model, bank)
        v.predictions.update(
            infer(v.predictions["reset"], v.predictions["memory"], heads)
        )
    pivot = q.v.c.pivot(seed, k)
    damage = m.validate(path, models[1], pivot)
    changed = restore(path, models[1], pivot, heads)
    result = m.score(seed, k, kind, interrupt, {"memory": path}, damage)
    result["joint_changed"] = changed
    return result


def batch(seed, idx, weights, model, bank, models, heads):
    return [
        run(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            weights,
            model,
            bank,
            models,
            heads,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    models = fit(seeds[0] + 50000)
    heads = learn(seeds[0] + 60000, models[1])
    reports = [
        batch(s, i, weights, model, bank, models, heads) for i, s in enumerate(seeds)
    ]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [coef.tolist() for coef in models],
        "heads": [h.tolist() for h in heads],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
