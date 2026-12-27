"""Remove the history-only offset using a shared signed message and two passes."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarpetrel as c
import rtm_repair_memodaydory_swanbird as s
import torch
from rtm_repair_memodaydory_cedarpetrel import K, b, g, h, vec

SEEDS = range(49101001, 49101003)
TRAIN = (
    (0.9, 0.4, 0.95, 0.8, 2, 1, 1),
    (0.95, 0.8, 0.9, 0.4, 1, 2, 1),
    (0.8, 0.7, 0.7, 0.6, 1, 1, 3),
    (0.85, 0.55, 0.93, 0.7, 2, 3, 1),
)


def table(p, side):
    v, e = p[2 * side : 2 * side + 2]
    a = 2 * (1 - side)
    w = p[4:]
    _, l, d = g.model(v, e, w)
    _, r, _ = g.model(*p[a : a + 2], w)
    l, d, r = l[h.REP], d[h.REP], r[h.REP]
    z = (l * w) @ r.T
    return ((d * w)[:, None, :] * r[None, :, :]) / z[:, :, None], (d * w) / (l @ w)[
        :, None
    ]


def dataset(rng):
    data = []
    for pars in TRAIN:
        p = np.array(pars)
        p[4:] /= p[4:].sum()
        fit = s.fit(s.sample(rng, p, 2048)[0])[-1]
        raw, y = s.sample(rng, p, 512)
        side = rng.integers(2, size=len(y))
        row = np.arange(len(y))
        ids = K[g.encode(raw)]
        i = ids[row, side]
        j = ids[row, 1 - side]
        x = np.stack([table(fit, k)[0] for k in range(2)])
        data.append(
            (c.tools(i), vec(x[side, i, j]), vec(y[row, side] * raw[row, side, 0]))
        )
    return tuple(torch.cat(t, 0) for t in zip(*data, strict=True))


def train(seed, idx, basic, data):
    mode = "freeze"
    net, head, theta, main, init, second = b.init(seed)
    write = init[:1].repeat(1, 2) * 3
    read = second[:, 0].clone()
    params = main + [write, read]
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.015)
    for task, j in b.order(mode):
        opt.zero_grad(set_to_none=True)
        if task and j == 0 and mode == "freeze":
            for p in main:
                p.requires_grad_(False)
        net.w[b.n.K] = b.expand(theta)
        ids = idx[task, j]
        if task:
            x, z, y = data
            shift = z[ids].sum(1, keepdim=True) @ write
            v = (
                (b.forward(net, x[ids], 1, shift) - b.forward(net, x[ids], 1, -shift))
                @ read
            ) / 2
            loss = b.losses(v, y[ids])
        else:
            x, y = basic
            loss = b.losses(b.forward(net, x[ids]) @ head, y[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for p in params:
        p.requires_grad_(False)
    net.w[b.n.K] = b.expand(theta)
    return net, head, write, read


def arms(p, side, left, both, coef):
    z, own = table(p, side)
    x = c.tools(np.repeat(np.arange(32), 32))
    v = vec(z.reshape(-1, 3))
    net, _, w, r = left
    old = b.forward(net, x, 1, v @ w) @ r
    base = b.forward(net, x)
    lin = v @ coef[0]
    output = torch.cat([base, v], 1) @ coef[1]
    net, _, w, r = both

    def project(u):
        return b.forward(net, x, 1, u.sum(1, keepdim=True) @ w) @ r

    pos, neg = project(v), project(-v)
    single = vec(np.repeat(own, 32, axis=0))
    selfscore = project(single) - project(-single)

    def expand(t):
        y = c.expand(g.sign(t.numpy().reshape(32, 32)))
        return y.T if side else y

    return {
        k: expand(t)
        for k, t in {
            "old": old,
            "linear": lin,
            "output": output,
            "positive": pos,
            "odd": pos - neg,
            "reverse": neg - pos,
            "off": b.forward(net, x) @ r,
            "own": selfscore,
        }.items()
    }


def assess(t, u, v, baseline):
    z, a, d, j = t
    first = (z + u * a) / 2
    changed = u != baseline[0]
    return [
        float(i)
        for i in (
            first.sum(),
            ((z + v * d) / 2).sum(),
            ((z + u * a + v * d + u * v * j) / 4).sum(),
            first[changed].sum(),
            (z - first)[changed].sum(),
            z[changed].sum(),
            z[v != baseline[1]].sum(),
        )
    ]


def trial(seed):
    rng = np.random.default_rng(seed)
    data = dataset(rng)
    basic = c.general(rng, 2048)
    idx = torch.randint(
        len(data[0]), (2, 128, 64), generator=torch.Generator().manual_seed(seed + 2000)
    )
    left = c.train(seed, idx, basic, data, "freeze")
    both = train(seed, idx, basic, data)
    coef = c.fit_control(left, data)
    x, y = c.general(rng, 1024)

    def basic_pred(params):
        return b.forward(params[0], x) @ params[1]

    assert torch.equal(basic_pred(left), basic_pred(both))
    hit = int((torch.sign(basic_pred(left)) == y).sum())
    env = []
    for p in s.LAWS:
        fit = s.fit(s.sample(rng, p, 2048)[0])[-1]
        t = s.exact(p)
        a, d = [arms(fit, i, left, both, coef) for i in (0, 1)]
        baseline = s.rule(fit)
        choices = {k: (a[k], d[k]) for k in a}
        choices.update(filter=baseline, selfonly=s.rule(fit, True))
        env.append({k: assess(t, *v, baseline) for k, v in choices.items()})
    return {"seed": seed, "general": hit, "env": env}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
