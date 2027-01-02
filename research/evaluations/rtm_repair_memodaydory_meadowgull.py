"""Separate latent filters with model weights frozen before the test split."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_brownsnipe as world

b, z, c, f, fit = world.b, world.z, world.c, world.f, world.fit
start, prior, scan, reset, evidence = (
    world.start,
    world.prior,
    world.scan,
    world.reset,
    world.evidence,
)
SEEDS = range(112301001, 112301005)
PAIR = (0.72, 0.47)
LEVELS = np.array([0, 0.08, 0.16, 0.24, 0.32, 0.12])
PATHS = (
    (0, 4),
    (6, 22),
    (18, 25),
    (22, 1),
    (27, 35),
    (8, 29),
    (12, 0),
    (13, 15),
    (21, 22),
    (26, 7),
    (30, 34),
    (32, 5),
)


def draw(rng, wires, mode, eps, n=16):
    dev, obs, _ = generate(rng, n, wires, mode, eps)
    return dev, obs


def generate(rng, n, wires, modes, rate):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[modes, rng.integers(32, size=n)]
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.245)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.205).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.085), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.105),
        c.drawsign(rng, shape),
        rng.random(shape),
        world.RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.085),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.065),
    )
    v = c.Device(
        sign, k, b, (a.prod(-1),), drive, rng.integers(3, size=shape), np.zeros(n), end
    )
    g = sign * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.055)
    bad = rng.random(n) < rate
    return v, np.where(bad[:, None], c.drawsign(rng, shape), g), bad


def stream(rng, net, k, wires, u, v, rate):
    old, g = draw(rng, wires, u, rate, 80)
    first = start(rng, old)
    p = prior(net, k, z.execute(old, first, first.j), g)
    batches = []
    for mode in (u, v, v, u):
        dev, obs, bad = generate(rng, 16, wires, mode, rate)
        e = start(rng, dev)
        rec = z.execute(dev, e, e.j)
        batches.append((dev, obs, bad, rec, evidence(net, k, rec, obs)))
    return p, batches


def fit_rates(rng, net, k, wires, rate):
    pool = [p for p in product(range(35), repeat=2) if p[0] != p[1] and p not in PATHS]
    costs = np.zeros(5)
    for i in rng.choice(len(pool), 24, replace=False):
        p, batches = stream(rng, net, k, wires, *pool[i], rate)
        like = np.vstack([v[-1] for v in batches])
        costs += [scan(reset(p, 35), like, PAIR, e)[2] for e in LEVELS[:5]]
    weights = np.exp(costs.min() - costs)
    weights /= weights.sum()
    return np.array(
        [
            np.eye(6)[costs.round(12).argmin()],
            np.eye(6)[5],
            np.r_[weights, 0],
            np.r_[0.9 * weights + 0.02, 0],
        ]
    )


def aggregate(weights, priors):
    # Condition model weights on the informative component, before applying its likelihood.
    joint = weights * (1 - LEVELS)
    return weights @ LEVELS, np.einsum(
        "ki,ind->knd", joint / joint.sum(1, keepdims=True), priors
    )


def grade(net, k, batch, weights, priors):
    dev, obs, bad, rec, like = batch
    q = b.e.posterior(net, rec)[1]
    truth, side, seen = c.query(dev, dev.task)
    rows = []
    eps, p = aggregate(weights, priors)
    for e, v in zip(eps, p, strict=True):
        l = 16 * fit.t.tables(k, v @ world.P, obs)
        h = l[:, world.d.U]
        mean = (q * h).sum(1)
        assert abs(mean - (16 * like * v).sum(1)).max() < 1.0e-10
        total = e + (1 - e) * mean
        risk = e / total
        post = q * (e + (1 - e) * h) / total[:, None]
        check = q * risk[:, None] + (1 - risk[:, None]) * q * h / mean[:, None]
        assert abs(post - check).max() < 1.0e-10

        def predict(
            prob, h=h, q=q, net=net, dev=dev, truth=truth, side=side, seen=seen
        ):
            w = world.d.norm(q * (prob + (1 - prob) * h))
            val = c.take((w @ net.target[b.e.FLIP]).round(12), dev.task)
            flags = c.infer(val, side, seen) == truth
            return [
                int(flags[:, :, 0].sum()),
                int(flags[:, :, 1].sum()),
                int(flags.all(-1).sum()),
            ], val >= 0

        hits, x = predict(e)
        recycled, y = predict(risk[:, None])
        low = risk < 0.1
        rows.append(
            [
                float(((risk - bad) ** 2).sum()),
                float(-np.log(total).sum()),
                int(low.sum()),
                float(risk[low].sum()),
                int(bad[low].sum()),
                *hits,
                *recycled,
                int((x != y).sum()),
            ]
        )
    return np.array(rows)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    net, rho = world.train(rng)
    k, wires = f.kernel(rho), world.links(rng)
    weights = fit_rates(rng, net, k, wires, rate)
    out = []
    for u, v in PATHS:
        p, batches = stream(rng, net, k, wires, u, v, rate)
        l = np.vstack([b[-1] for b in batches])
        pred = np.array([scan(reset(p, 35), l, PAIR, e)[0] for e in LEVELS])
        out.append(
            sum(
                grade(net, k, batch, weights, pred[:, 16 * i : 16 * i + 16])
                for i, batch in enumerate(batches)
            ).tolist()
        )
    return {
        "rows": out,
        "weights": weights.tolist(),
        "e": (weights @ LEVELS).tolist(),
        "rate": rate,
    }


def study(seeds=SEEDS):
    return [trial(s, r) for s, r in zip(seeds, [0.06, 0.14, 0.22, 0.30], strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
