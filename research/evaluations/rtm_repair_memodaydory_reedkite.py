"""Decision envelope for arbitrary continuous per-head gains with fixed requests."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_garnetweaver as learn
import torch

m, b, gen, route = learn.m, learn.b, learn.gen, learn.route
SEEDS = range(104301001, 104301005)
CORNERS = np.array(list(product([False, True], repeat=4)))


def box(args, feat):
    s = m.f.prefix(args)[0]
    val = b.vec(feat)
    amps = []
    error = 0.0
    for off in range(3):
        for a in (-1.0, 1.0):
            out = route.tail(args, s, val, a, offset=off)[1]
            ref = route.route(args, s, val, a, True, off)[1]
            error = max(error, float(abs(out - ref).max()))
            amps.append(ref[:, :, 1].numpy())
    low, high = np.min(amps, 0), np.max(amps, 0)
    mass = float(np.maximum(abs(low), abs(high)).sum(1).max())
    assert mass + 1e-9 < 1 and error < 1.0e-10
    assert np.all((low <= feat[:, :, 1]) & (feat[:, :, 1] <= high))
    return low, high, mass, error


def envelope(system, tokens, w):
    dev, obs, event, _x, cue, args, _plain = tokens
    net, rho, k = system[3:6]
    tab = learn.fit.t.tables(k, w @ gen.P, obs)
    j = b.t.choose(event, gen.reward(net, event, dev, tab))
    rec = gen.z.execute(dev, event, j)
    feat = m.features(w, rho)
    low, high, mass, err = box(args, feat)
    post = b.e.posterior(net, rec)[1]

    def value(f):
        prob = m.read(f, cue.numpy())
        r = b.d.norm(post * prob[:, b.d.U])
        return b.c.take(r @ net.target[b.e.FLIP], dev.task)

    vals = []
    f = feat.copy()
    for corner in CORNERS:
        f[:, :, 1] = np.where(corner, high, low)
        vals.append(value(f))
    lo, hi = np.min(vals, 0), np.max(vals, 0)
    base = value(feat)
    assert np.all((base >= lo - 1e-12) & (base <= hi + 1e-12))
    pos = base.round(12) >= 0
    flips = (lo.round(12) < 0) & (hi.round(12) >= 0)
    # Include near-boundary values in a second, deliberately conservative count.
    possible = (lo <= -4e-13) & (hi >= -6e-13)
    assert np.all(~flips | possible)
    truth, side, read = b.c.query(dev, dev.task)

    def hits(sign):
        return (b.c.infer(np.where(sign, 1, -1), side, read) == truth).all(-1)

    good = hits(pos)
    alt = hits(~pos)
    change = ~good & alt
    return (
        [
            int(mask.sum())
            for mask in (
                good,
                flips,
                possible,
                flips & change,
                possible & change,
                possible & good,
            )
        ],
        mass,
        err,
        gen.evidence(net, k, rec, obs),
    )


def trial(seed):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    net, _, k, wires = system[3:]
    pair = learn.rates.train(net, k, wires, rng)
    out = []
    with torch.no_grad():
        for u, v in gen.PATHS:
            old, g = gen.history(rng, wires, u)
            start = gen.prior(net, k, old, g)
            state = start
            for mode in (u, v, np.where(np.arange(16) < 8, v, u), u):
                tokens = gen.batch(system, rng, mode)
                first = gen.evidence(net, k, tokens[2], tokens[1])
                w, _ = learn.rates.scan(state, start, first, pair)
                scores, mass, err, like = envelope(system, tokens, w)
                _, state = learn.rates.scan(state, start, like, pair)
                out.append((scores, mass, err))
    return {"pair": pair, "rows": out}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
