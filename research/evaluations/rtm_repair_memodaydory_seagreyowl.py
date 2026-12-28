"""Break-even of a bound for four sign contractions before gather overhead."""

import json

import numpy as np
import rtm_repair_memodaydory_alderlark as learn

gen = learn.gen
b, z = gen.b, gen.z
SEEDS = range(109701001, 109701005)
WIDTHS = (1, 4, 16, 64, 256, 768)


def ledger(mask, w):
    blocks = mask.reshape(-1, 2 * w).sum(-1)
    return [
        int((4 * blocks > 2 * w).sum()),
        int((3 * blocks > 2 * w).sum()),
        int((4 * blocks - 2 * w).sum()),
        int((3 * blocks - 2 * w).sum()),
    ]


def check(net, post, task, event):
    u = gen.d0.util.contraction(post, task, net, event, False)[0]
    sparse, work = gen.d0.util.contraction(post, task, net, event, True)
    rate = net.rate[b.e.FLIP].T[:2][None] * event.due[:, None, None]
    t = b.t.target(net, task)
    weight = post[:, None] * rate
    mu = net.probe[b.e.FLIP].T
    eligible = (abs(weight @ t) >= (weight * abs(mu[:2])) @ abs(t)).all(-1)
    assert eligible.sum() == work[0]
    err = float(abs(u - sparse).max())
    j = b.t.choose(event, u)
    assert err < 1.0e-10 and np.array_equal(j, b.t.choose(event, sparse))
    return j, eligible, err


def trial(seed):
    rng = np.random.default_rng(seed)
    net, rho = gen.train(rng)
    k, wires = gen.f.kernel(rho), gen.links(rng)
    pair = learn.train(net, k, wires, rng)["pair"]
    errors = []
    groups = []
    for u, v in gen.PATHS:
        old, g = gen.history(rng, wires, u)
        s = learn.reset(gen.prior(net, k, old, g), 35)
        for mode in (u, v, np.where(np.arange(16) < 8, v, u), u):
            dev, obs = gen.draw(rng, 16, wires, mode)
            event = gen.start(rng, dev)
            p = learn.scan(s, gen.evidence(net, k, event, obs), pair)[0]
            tab = gen.fit.t.tables(k, p @ gen.P, obs)
            post = gen.d.norm(b.e.posterior(net, event)[1] * tab[:, gen.d.U])
            j, mask, err = check(net, post, dev.task, event)
            groups.append(mask)
            errors.append(err)
            rec = z.execute(dev, event, j)
            s = learn.scan(s, gen.evidence(net, k, rec, obs), pair)[1]
    mask = np.vstack(groups)
    return {
        "error": max(errors),
        "groups": int(mask.sum()),
        "blocks": [ledger(mask, w) for w in WIDTHS],
    }


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
