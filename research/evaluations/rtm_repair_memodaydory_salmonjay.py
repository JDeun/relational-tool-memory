"""Learn to write discovered relations from a small, editable count bank."""

import json

import numpy as np
import rtm_repair_memodaydory_pearlcrane as r
import torch

g = r.g
h = r.k.h
SEEDS = range(63001001, 63001003)


def history(rng, n, flip):
    x, y = g.archive(rng, n)
    y[:, 2] ^= int(flip)
    return x, y


def write(pack, counts, axes):
    cache, ev, q = pack
    p = r.freq(counts)[:, axes]
    odds = np.log(p / (1 - p))
    rows = ev.clone()
    rows[:, :, -3:] = h.v.vec(np.eye(3)[None] * odds[:, :, None])
    summary = q.clone()
    summary[:, 3:6] = h.v.vec(odds)
    return cache, rows, summary


def learn(net, init, episodes, mode):
    params = [p.clone().requires_grad_() for p in init]
    opt = torch.optim.Adam(params, lr=0.016)
    for inputs, x, y in episodes:
        opt.zero_grad(set_to_none=True)
        logits = h.logits(net, inputs, params, mode)
        loss = torch.nn.functional.cross_entropy(logits[x], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [p.detach() for p in params]


def fit(seed, rng, modes=h.MODES):
    net, pack, init, _, main = h.foundation(seed, rng)
    x, y = g.archive(rng, 1024)
    axes = np.array(r.fit(x, y)[0]) - 1
    archive = r.counts(x, y)
    train = []
    for _ in range(128):
        u, t = history(rng, 128, rng.integers(2))
        bank = r.counts(u[:64], t[:64])
        inputs = write(pack, bank, axes)
        train.append(
            (
                inputs,
                torch.tensor(u[64:] @ g.CODES),
                torch.tensor(g.ID[t[64:] @ g.CODES]),
            )
        )
    params = {mode: learn(net, init, train, mode) for mode in modes}
    return (net, pack, axes, archive, params), h.check(net, main)


def mixture(p, count):
    both = np.stack([p, p[:, np.arange(8) ^ 1]])
    z = (count[None] * np.log(both)).sum((1, 2))
    w = g.norm(np.exp(z - z.max()))
    return (w[:, None, None] * both).sum(0)


def models(system, bank):
    net, pack, axes, archive, params = system
    old = r.decode(r.freq(archive), axes)
    direct = r.decode(r.freq(bank), axes)
    out = {
        "flat": np.ones((8, 8)) / 8,
        "old": old,
        "select": direct,
        "triple": g.norm(bank + 0.5),
        "mix": mixture(old, bank),
        "jointmix": mixture(g.norm(archive + 0.5), bank),
    }
    x = write(pack, bank, axes)
    for k, p in params.items():
        ab = h.v.ABLATE if k in h.MODES[:2] else {"": (1, 1)}
        for suffix, scale in ab.items():
            out[k + suffix] = torch.softmax(h.logits(net, x, p, k, scale), 1).numpy()
    return out


def panel(rng, n, flip, size=128):
    x = rng.integers(2, size=(size, 3))
    z = []
    truth = []
    for u in x:
        record, (a, _) = g.c.wire(rng, n)
        parts = 1 << np.arange(n)
        part = rng.choice(parts[parts & record[1][0] > 0])
        w, keys, weights = r.k.s.weighted(record, part)
        key = a, rng.choice(keys, p=g.norm(weights))
        j = rng.choice(8, p=g.law(u[None], flip)[0])
        truth.append(g.c.simulator(record, key, j))
        z.append(w / w.sum((2, 3), keepdims=True))
    return (x, np.stack(z)), tuple(map(np.array, zip(*truth, strict=True)))


def trial(seed):
    rng = np.random.default_rng(seed)
    system, general = fit(seed, rng)

    def evaluate(e):
        bank = r.counts(*history(rng, 64, e % 2))
        p = models(system, bank)
        (x, z), key = panel(rng, 11 + e // 2, e % 2)
        return g.evaluate(z, key, {k: q[x @ g.CODES] for k, q in p.items()})

    return {
        "seed": seed,
        "axes": (system[2] + 1).tolist(),
        "general": general,
        "env": [evaluate(e) for e in range(4)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
