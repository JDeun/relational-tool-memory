"""Matched shared and unrelated causes with a six-output miniature Dory."""

import json

import numpy as np
import rtm_repair_memodaydory_greyhen as r
import rtm_repair_memodaydory_pepperhawk as p
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_redwingfinch import forward, vec

d, c = p.d, p.c
SEEDS = range(86701001, 86701004)


def queries(rng, n):
    x = rng.uniform(-1.0, 1.0, (n, 4, 8))
    sign = c.drawsign(rng, (n, 6))
    x[:, -1, :6] = sign * rng.uniform(0.12, 1.0, (n, 6))
    return vec(x), vec(sign)


def fit(seed, rng):
    _, _, net, _ = r.init(seed)
    head = vec(rng.normal(0, 0.18, size=(8, 6)))
    train = [
        v
        for k, v in net.w.items()
        if k.startswith(tuple("model.layers." + str(j) + "." for j in range(3)))
    ] + [head]
    for v in train:
        v.requires_grad_(True)
    opt = torch.optim.Adam(train, lr=0.013)
    x, y = queries(rng, 2048)
    for i in torch.tensor(rng.integers(2048, size=(96, 64))):
        opt.zero_grad(set_to_none=True)
        pred = forward(net, x[i]) @ head
        F.softplus(-pred * y[i]).mean().backward()
        torch.nn.utils.clip_grad_norm_(train, 1.0)
        opt.step()
    for v in train:
        v.requires_grad_(False)
    assert int(torch.linalg.matrix_rank(head)) == 6
    return net, head


def more(net, s, reading):
    ll = (1 + net.params[0] * reading[:, None, :] * d.S).prod(2)
    return d.norm(s * ll)


def pair(net, head, rng, dev):
    x, y = queries(rng, len(dev.kind))
    fixed = x.clone()
    aligned = y.clone()
    aligned[:, :4] = vec(dev.sign * c.drawsign(rng, dev.sign.shape, 0.21))
    fixed[:, -1, :4] = aligned[:, :4] * x[:, -1, :4].abs()
    out = {}
    for key, a, obs in (("free", x, y), ("linked", fixed, aligned)):
        h = forward(net, a)
        logits = h @ head
        out[key] = (h, obs, logits)
    return out


def evidence(ep, net):
    log = p.log(ep)
    s = d.posterior(net, log.hist)
    return s, d.read(net, s, log[1:]), log


def check(system, rng, ep):
    net, head, m = system
    dev = ep.dev
    _, s, _ = evidence(ep, m)
    out = {}
    for key, (_, obs, logits) in pair(net, head, rng, dev).items():
        z = obs[:, :4].numpy()
        values = {
            "ignore": s @ m.target,
            "raw": more(m, s, z) @ m.target,
            "learned": more(m, s, logits[:, :4].sign().numpy()) @ m.target,
            "reverse": more(m, s, -z) @ m.target,
        }
        out[key] = {
            "scores": c.grade(dev, dev.task, values, "ignore"),
            "general": int((obs == logits.sign()).sum()),
        }
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    net, head = fit(seed, rng)
    m = p.train(rng)
    x, y = queries(rng, 1024)
    logits = forward(net, x) @ head
    env = [check((net, head, m), rng, p.draw(rng, 96, i)) for i in range(8)]
    return {
        "env": env,
        "hold": int((y == logits.sign()).sum()),
        "rank": int(torch.linalg.matrix_rank(head)),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
