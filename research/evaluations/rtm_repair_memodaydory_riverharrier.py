"""Four conditional memories and a shared memory updated on the same clock."""

import json

import numpy as np
import rtm_repair_memodaydory_bushchough as b
import rtm_repair_memodaydory_harborkite as t
import torch

a, l, r, c, f, vec = b.a, b.l, b.r, b.c, t.f, t.vec
SEEDS = range(71901001, 71901003)
MODES = ("write", "plain", "deep")


def inputs(e):
    x = vec(e)
    x = torch.cat(
        (x[:, :, :, :2] * 4, x[:, :, :, 2:], torch.ones_like(x[:, :, :, 2:])), 3
    )
    return torch.cat((x.mean(2, keepdim=True), x), 2)


def init(rng):
    return [
        vec(rng.normal(0, 0.13, size=shape))
        for shape in [(8, 8), (4, 8), (8, 8), (8, 8), (4, 8), (8, 8), (8, 2)]
    ]


def states(base, x, p, mode, start=None):
    net, cache = base
    h = x.new_zeros((len(x), 5, 8)) if start is None else start.contiguous()
    seq = []
    for obs in x.unbind(1):
        share = torch.cat((torch.zeros_like(h[:, :1]), h[:, :1].expand(-1, 4, -1)), 1)
        memory = h @ p[0] + share @ p[2]
        info = obs @ p[1]
        gate = torch.sigmoid(h @ p[3] + obs @ p[4] + share @ p[5])
        raw = memory + info
        if mode in ("write", "expanded", "global_only", "local_only"):
            row = cache[0][:, -1:] + raw.reshape(-1, 1, 8)
            val = t.explicit(net, row, 1) if mode == "expanded" else net.layer(row, 1)
            raw = (val - cache[1][:, -1:]).reshape_as(h)
        elif mode == "deep":
            raw = torch.tanh(memory) + torch.tanh(info)
        elif mode == "output":
            raw = (cache[2][:, -1] + raw) - cache[2][:, -1]
        else:
            assert mode == "plain"
        h = gate * h + (1 - gate) * torch.tanh(raw)
        if mode == "global_only":
            h = torch.cat((h[:, :1], torch.zeros_like(h[:, 1:])), 1)
        if mode == "local_only":
            h = torch.cat((torch.zeros_like(h[:, :1]), h[:, 1:]), 1)
        seq.append(h)
    return torch.stack(seq, 1)


def read(h, p):
    v = h @ p[-1]
    return torch.tanh(v[:, 1:, 0] + v[:, :1, 1])


def learn(base, data, key, start, ix, mode):
    p = [x.clone().requires_grad_() for x in start]
    opt = torch.optim.Adam(p, lr=0.016)
    x = inputs(data[0])
    n, u = [vec(y.reshape(-1, 4)) for y in a.target(*data[1:], key)]
    for i in ix:
        opt.zero_grad(set_to_none=True)
        pred = read(states(base, x[i], p, mode)[:, -1], p)
        (u[i] * pred**2 - 2 * n[i] * pred).mean().backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [x.detach() for x in p]


def fit(seed, rng, modes=MODES):
    model, data, key = b.train(rng)
    net, _, _, ix, main = f.core.foundation(seed, rng, 128)
    base = f.backbone(net)
    start = init(rng)
    bank = {k: learn(base, data, key, start, ix % 512, k) for k in modes}
    return model, base, bank, f.core.check(net, main)


def priors(system, batch):
    model, base, bank, _ = system
    data = a.data(model[0], batch)
    x = inputs(data[0])
    scores = {}
    for k in (*bank, "output", "local_only", "global_only", "expanded"):
        p = bank[k] if k in bank else bank["plain" if k == "output" else "write"]
        h = states(base, x, p, k)
        if k == "write":
            saved = h
        if k == "expanded":
            assert torch.equal(saved, h)
        scores[k] = read(h[:, -1], p)
    assert torch.allclose(scores["plain"], scores["output"], rtol=1.0e-10, atol=1.0e-10)
    scores.update(neg=-scores["write"], swap=scores["write"].roll(1, 0))
    _, h, v = data
    out = b.predict(model, data)
    for k, z in scores.items():
        out[k] = c.norm(h + v * z.numpy().reshape(-1, 1))
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    system = fit(seed, rng)
    out = []
    for mode in range(len(l.TEST)):
        batch, z = l.batch(rng, 128, mode)
        scores = a.evaluate(system[0][0], batch, z, priors(system, batch))
        for group in scores.values():
            assert group["write"] == group["expanded"]
        out.append(scores)
    return {"general": system[3], "env": out}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
