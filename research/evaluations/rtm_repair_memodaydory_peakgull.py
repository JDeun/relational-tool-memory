"""Observation-local residual writes for counterexample-proposed interactions."""

import json

import numpy as np
import rtm_repair_memodaydory_sprucelark as s
import torch
from rtm_repair_memodaydory_eartheagle import STEPS, b, c, setup, vec

SEEDS = range(58001001, 58001003)
MODES = ("early", "middle", "output", "linear", "set")


def blank(fields):
    n, t, _, tests, base, _ = fields
    key = np.arange(1 << n)
    linear = int((base[0] ^ base[1:]) @ (1 << np.arange(n)))
    values = np.r_[t, tests]
    bit = (key[:, None] & values) == key[:, None]

    def signature(v):
        return (
            4 * v[..., 3:]
            + 2 * (v[..., 0:1] ^ v[..., 1:2])
            + (v[..., 0:1] ^ v[..., 2:3])
        )

    ix = signature(bit)
    offset = signature(base[0] ^ (s.sizes(n)[values & linear] & 1))
    out = np.zeros((6, 8))
    for w, scale, r in s.bank(n):
        p = np.stack([np.bincount(k, weights=w, minlength=8) for k in ix.T])
        two = np.stack([(p * p[:, np.arange(8) ^ i]).sum(1) for i in range(8)], 1)
        two[:, 0] -= w @ w
        out += (1 - r) * p + r * two / scale
    return np.maximum(
        np.take_along_axis(out, np.arange(8) ^ offset[:, None], 1) / 9, 0.0
    ).reshape(6, 2, 4)


def features(fields, z, aux):
    n, t, scan, _, _, _ = fields
    count, _, err = aux

    def bits(a):
        return (a[:, None] >> np.arange(8)) & 1

    raw = 2.0 * bits(np.r_[scan, t[:1]]) - 1.0
    raw[:, n:] = 0.0
    axes = bits(t[1:] ^ t[0])
    raw[-1] -= 0.5 * axes.sum(0)
    obs = bits(scan)
    q = bits(t[:1])[0]
    sign = 2 * err - 1
    events = np.column_stack(
        [raw[:8], sign, obs * sign[:, None], obs @ q, obs @ axes.T, obs.sum(1)]
    )
    exposure = z[:, 0].sum((1, 2))
    x = np.r_[
        n,
        q.sum(),
        np.log(count),
        err.mean(),
        np.log(exposure),
        z.sum(0)[0].sum(0) / exposure.sum(),
        events.mean(0),
    ]
    return raw, events, x, z


def sample(rng, env, test):
    fields, key = s.scene(rng, env)
    z, arms, aux = s.analyze(fields)
    if test:
        arms["blank"] = blank(fields)
    return features(fields, z, aux), (arms, key)


def trainset(rng, count):
    for _ in range(count):
        env = (
            int(rng.integers(5, 8)),
            rng.uniform(0.05, 0.95),
            np.exp(rng.uniform(np.log(0.12), np.log(1.9))),
        )
        yield sample(rng, env, False)


def prep(net, data, scale=None):
    raw, events, x, z = map(np.stack, zip(*data, strict=True))
    q = vec(raw)
    first = net.layer(q, 0)
    cache = first, net.layer(first, 1), b.forward(net, q)
    x = np.column_stack([x, cache[2].numpy()])
    if scale is None:
        scale = (
            events.mean((0, 1)),
            np.maximum(events.std((0, 1)), 0.05),
            x.mean(0),
            np.maximum(x.std(0), 0.05),
        )
    a, e, c0, v = scale
    return (cache, vec((events - a) / e), vec((x - c0) / v), z), scale


def latent(net, pack, idx, mode, params, sign=1):
    cache, ev, x, _ = pack
    w, u, r, lb, bias = params
    if mode == "linear":
        return x[idx] @ lb + bias
    rows = ev[idx] @ w
    q = x[idx] @ u
    update = sign * torch.cat([rows, q[:, None]], 1)
    if mode == "set":
        state = torch.tanh(q + torch.tanh(rows).mean(1))
    elif mode == "output":
        state = cache[2][idx] + q + rows.mean(1)
    else:
        j = int(mode == "middle")
        z = cache[j][idx] + update
        for i in range(j + 1, 3):
            z = net.layer(z, i)
        state = z[:, -1]
    return state @ r + bias


def weights(net, pack, idx, mode, params, sign=1):
    logits = latent(net, pack, idx, mode, params, sign)
    return torch.softmax(2 * torch.tanh(logits / 2), 1)


def train(net, pack, target, batches, mode, init):
    params = [p.clone().requires_grad_() for p in init]
    opt = torch.optim.Adam(params, lr=0.007)
    for idx in batches:
        opt.zero_grad(set_to_none=True)
        p = weights(net, pack, idx, mode, params)
        mass = (p[:, :, None] * target[idx]).sum(1)
        loss = -(mass[:, 0] / mass[:, 1]).clamp_min(1e-15).log().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [p.detach() for p in params]


def fit(seed, rng, count=768, steps=128):
    gen = torch.Generator().manual_seed(seed + 6000)
    ids = torch.randint(2048, (STEPS, 64), generator=gen)
    net, head, _, _ = setup(seed, ids, c.general(rng, 2048))
    q, y = c.general(rng, 1024)
    before = b.forward(net, q) @ head
    data, meta = zip(*trainset(rng, count), strict=True)
    pack, scale = prep(net, data)
    labels = [key[0] for _, key in meta]
    m = pack[-1][:, :, 0].sum(2)
    target = vec(np.stack([m[np.arange(count), :, labels], m.sum(2)], 2))
    dim = pack[2].shape[-1]
    init = [
        0.04 * torch.randn(shape, dtype=q.dtype, generator=gen)
        for shape in ((pack[1].shape[-1], 8), (dim, 8), (8, 9), (dim, 9), (9,))
    ]
    batches = torch.randint(count, (steps, 64), generator=gen)
    systems = {k: train(net, pack, target, batches, k, init) for k in MODES}
    assert torch.equal(before, b.forward(net, q) @ head)
    return (net, systems, scale), int((before.sign() == y).sum())


def predictions(system, data):
    net, systems, scale = system
    pack, _ = prep(net, data, scale)
    idx = torch.arange(len(data))
    out = {}
    for k, params in systems.items():
        for sign in (1, 0, -1) if k in ("early", "middle") else (1,):
            p = weights(net, pack, idx, k, params, sign).numpy()
            z = np.einsum("ni,niajk->najk", p, pack[-1])
            out[k + {1: "", 0: "_off", -1: "_neg"}[sign]] = (
                z / z[:, 0].sum((1, 2))[:, None, None, None]
            )
    return out


def evaluate(system, samples):
    data, meta = zip(*samples, strict=True)
    prob = predictions(system, data)
    return s.h.average(
        [
            s.evaluate({**arms, **{k: z[j] for k, z in prob.items()}}, key)
            for j, (arms, key) in enumerate(meta)
        ]
    )


def trial(seed):
    rng = np.random.default_rng(seed)
    system, gen = fit(seed, rng)
    return {
        "seed": seed,
        "general": gen,
        "env": [
            evaluate(system, [sample(rng, e, True) for _ in range(128)]) for e in s.TEST
        ],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
