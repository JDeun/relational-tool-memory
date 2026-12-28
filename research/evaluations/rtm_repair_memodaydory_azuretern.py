"""Localize precision loss to storing the changed latent value before reading it."""

import json

import numpy as np
import rtm_repair_memodaydory_aspencrane as a
import torch

b = a.b
SEEDS = range(93701001, 93701005)


def bf(x):
    return x.bfloat16().float()


def example():
    h = torch.full((2, 1), 1.5)
    r = torch.tensor([[0.125], [-0.125]])
    d = torch.eye(1)
    y = a.transform(h, r, d, d)
    assert torch.equal(bf(y), h)
    return [float(v) for v in (y[0, 0], y[1, 0], bf(y)[0, 0], bf(y)[1, 0])]


def options(x, r, d, inv):
    y = a.transform(x, r, d, inv)
    big = bf(a.transform(x, r, d, inv, eps=1 / 8))
    z = (x @ d) * r
    delta = (a.EPS * z) @ inv
    scores = {
        "sign": (x @ d).sign() * r,
        "bf": a.recover(bf(y), x, d),
        "half": a.recover(y.half().float(), x, d),
        "early": a.recover(y, x, d),
        "big": a.recover(big, x, d, 1 / 8),
        "delta": ((delta @ d) / a.EPS / (x @ d).abs().clamp_min(1.0e-12)).clamp(
            -0.999999, 0.999999
        ),
        "patch": a.recover(x, x, d),
    }
    return scores, y, big


def assess(suite, rng, u, v):
    ledger, g, first, dev, obs, r, h, target = b.context(suite, rng, u, v)
    net, k, base = suite.model, suite.kernel, suite.base
    w = b.s.trust(net, k, ledger, first)
    d = suite.decoders[0].float()
    inv = suite.param("coordinate")[0][1].float()
    x = bf(h[:, -1])
    rel = suite.rel(w).float()
    score, y, big = options(x, rel, d, inv)
    cue = (x @ d).sign().numpy()
    mem, idx, _ = b.prev.write(b.s.table(k, w), cue)
    raw = b.s.trust(net, k, ledger, g)
    tables = {name: b.probs(z.double().numpy()) for name, z in score.items()}
    tables.update(
        adapter=b.prev.restore(mem, idx),
        raw=b.s.table(k, raw)[15 ^ b.f.index(obs)[:, None] ^ np.arange(16)],
    )
    chosen = {name: b.actions(net, r, dev, p) for name, p in tables.items()}
    out = {
        name: b.decode(net, b.execute(dev, r, chosen[name]), p)
        for name, p in tables.items()
    }

    def pred(z):
        return b.c.take(z, dev.task) >= 0

    def general(z):
        block = base.layer(b.join(h, z.double()), 1)
        return (base.layer(block, 2)[:, -1] @ suite.head).sign()

    clean = general(x)
    general_scores = [
        [int((p == target).sum()), int((p != clean).sum())]
        for p in (clean, general(bf(y)), general(big))
    ]
    assert torch.equal(score["patch"], torch.zeros_like(rel))

    def stats(key, z):
        diff = z - score["sign"]
        return [
            int((chosen[key] != chosen["sign"]).sum()),
            int((pred(out[key]) != pred(out["sign"])).sum()),
            float(diff.square().mean()),
            int((z == 0).sum()),
        ]

    return {
        "scores": b.h.grade(dev, out, "sign"),
        "general": general_scores,
        "compare": {key: stats(key, z) for key, z in score.items()},
        "erased": int((bf(y) == x).all(1).sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    suite = a.Coordinates(seed, rng)
    suite.train(rng)
    with torch.no_grad():
        return [assess(suite, rng, u, v) for u, v in b.PATHS]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    x = b.h.report([trial(seed) for seed in seeds], seeds, "early", b.N)
    return dict(x, example=example())


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
