"""Separate projections of the target and peers, coupled through a delayed internal write."""

import json

import numpy as np
import rtm_repair_memodaydory_riverharrier as t
import torch

a, l, r, c, b, f, vec = t.a, t.l, t.r, t.c, t.b, t.f, t.vec
SEEDS = range(72901001, 72901004)
MODES = ("late", "linear", "nonlinear")


def prepare(e):
    z = t.inputs(e)[:, :, 1:, :3]
    peer = (z.sum(2, keepdim=True) - z) / 3
    return [y.transpose(1, 2).reshape(-1, 24) for y in (z, peer)]


def coefficient(base, x, y, p, k):
    net, cache = base
    first = x @ p[0] + p[2]
    second = y @ p[1]
    z = first + second + first * second
    if k in ("late", "explicit"):
        rows = cache[1] + torch.stack((first, second, z), 1)
        out = net.layer(rows, 2) if k == "late" else t.t.explicit(net, rows, 2)
        z = out[:, -1] - cache[2][:, -1]
    elif k == "output":
        z = (cache[2][:, -1] + z) - cache[2][:, -1]
    elif k == "nonlinear":
        z = torch.tanh(z)
    else:
        assert k == "linear"
    return torch.tanh((z @ p[3]).flatten() + p[4])


def learn(base, data, key, mode, start, batches):
    x, y = prepare(data[0])
    n, u = [vec(a0) for a0 in a.target(*data[1:], key)]
    p = [q.clone().requires_grad_() for q in start]
    opt = torch.optim.Adam(p, lr=0.014)
    for i in batches:
        opt.zero_grad(set_to_none=True)
        s = coefficient(base, x[i], y[i], p, mode)
        (u[i] * s**2 - 2 * n[i] * s).mean().backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [q.detach() for q in p]


def test(model, base, bank, rng, mode):
    batch, z = l.batch(rng, 128, mode)
    data = a.data(model[0], batch)
    priors = b.predict(model, data)
    e, h, v = data
    x, y = prepare(e)

    def push(k, t):
        priors[k] = c.norm(h + v * t.numpy()[:, None])

    for name, p in bank.items():
        coef = coefficient(base, x, y, p, name)
        push(name, coef)
        push(name + "_swapped", coefficient(base, x, y.roll(4, 0), p, name))
        push(name + "_alone", coefficient(base, x, y * 0, p, name))
        if name == "late":
            alt = coefficient(base, x, y, p, "explicit")
            assert torch.equal(coef, alt)
            push("expanded", alt)
            push("neg", -coef)
        if name == "linear":
            out = coefficient(base, x, y, p, "output")
            assert torch.allclose(coef, out, atol=1.0e-10, rtol=0)
            push("output", out)
    target = np.eye(4)[z.change @ r.KEY]
    scores = a.evaluate(model[0], batch, z, priors)
    assert all(g["late"] == g["expanded"] for g in scores.values())
    return dict(
        error={k: float(((y - target) ** 2).sum()) for k, y in priors.items()}, **scores
    )


def trial(seed):
    rng = np.random.default_rng(seed)
    model, data, key = b.train(rng)
    net, _, _, batches, main = f.core.foundation(seed, rng, 128)
    base = f.backbone(net)
    start = [
        vec(rng.normal(0, 0.08, size=shape))
        for shape in ((24, 8), (24, 8), (8,), (8, 1), (1,))
    ]
    ix = (batches % 512) * 4 + torch.tensor(rng.integers(4, size=tuple(batches.shape)))
    bank = {k: learn(base, data, key, k, start, ix) for k in MODES}
    out = [test(model, base, bank, rng, i) for i in range(len(l.TEST))]
    return {"env": out, "general": f.core.check(net, main)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
