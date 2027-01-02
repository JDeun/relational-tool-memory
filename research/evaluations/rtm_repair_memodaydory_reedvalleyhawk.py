"""Learn to discount conflicting history from the next observed intervention."""

import json

import numpy as np
import rtm_repair_memodaydory_flintcoastmartin as i
from rtm_repair_memodaydory_flintcoastmartin import a, c, d, e, f, h, s, t, transfer

SEEDS = range(174301001, 174301005)


def fixture(rng, old, new, coef):
    return tuple(f.evidence(h.fixture(rng, z, 4), coef) for z in (old, new))


def options(log, beta):
    old, new = log
    p = i.prior(old, beta)
    reset = i.update(np.full_like(p, 1 / 3), new)
    both = i.update(p, new)
    conflict = (p @ f.SIG) * (reset @ f.SIG) < 0
    return p, reset, both, conflict


def draw(seed, k, n, coef):
    rng = np.random.default_rng(seed + 16000)
    site = (0, 1, 2, 0)[k // 2]
    old, new = transfer.deploy(rng, site, 2 * n)
    if k >= 6:
        new = -new
    return site, new, fixture(rng, old, new, coef)


def solve(x, z):
    delta = z - x

    def grad(v):
        return float((-delta / (x + v * delta)).mean())

    if grad(0) >= 0:
        w = 0.0
    elif grad(1) <= 0:
        w = 1.0
    else:
        l, r = 0.0, 1.0
        for _ in range(48):
            mid = (l + r) * 0.5
            if grad(mid) < 0:
                l = mid
            else:
                r = mid
        w = 0.5 * (l + r)
    risk = lambda t: float(-np.log(t).mean())
    return [w, risk(x), risk(z), risk(x + w * delta)]


def train(seed, coef, n=32768):
    beta = i.train(seed, coef, n // 4)
    rng = np.random.default_rng(seed + 22000)
    data = []
    for site, count in enumerate((n // 2, n // 4, n // 4)):
        old, new = transfer.deploy(rng, site, count)
        if site == 0:
            new = np.where(rng.random(count) < 0.25, -new, new)
        _, reset, both, conflict = options(fixture(rng, old, new, coef), beta[site])
        lik = f.evidence(h.fixture(rng, new, 1), coef)[0] * 0.5
        data.append(
            np.column_stack([conflict, (reset * lik).sum(1), (both * lik).sum(1)])
        )
    mat = np.concatenate(data)
    return [beta, [solve(*mat[mat[:, 0] == key, 1:].T) for key in (0, 1)]]


def blend(reset, both, w):
    return reset + (both - reset) * w[:, None]


def infer(log, params, site):
    beta, loss = params
    p, reset, both, conflict = options(log, beta[site])
    weight = np.array(loss)[:, 0][conflict.astype(int)]
    post = blend(reset, both, weight)
    reset0 = log[1].prod(0)
    reset0 /= reset0.sum(1, keepdims=True)
    ref = blend(reset0, i.explicit(*log, beta[site]), weight)
    return (
        post,
        ref,
        {"target": reset @ f.SIG, "prior": p @ f.SIG, "always": both @ f.SIG},
        conflict,
    )


def report(seed, k, n, trained, new, post, ref, others, info):
    coef, model = trained
    mu = post @ f.SIG
    task = e.Cycle(seed, k, n, f.shift.orient(d.COEF, new), step=1, size=8)
    w, _, _, act, y, x = s.observe(task, model[0])
    j = np.minimum(act, 2)
    parts = e.channels(x, model, 1)

    def read(z, ind=False, obs=y):
        return c.weights(d.channels(w, f.shift.orient(coef, z), ind), j, obs)

    def vote(r):
        return t.vote(c.mix(parts, r))

    r = read(mu)
    exact = h.expansion(w, j, y, coef, ref)
    err = max(float(abs(post - ref).max()), float(abs(np.asarray(r) - exact).max()))
    old, recent = a.a.values(w.z)
    mark = 2 * w.z.q - 1
    aa, dd = f.shift.orient(coef, mu)
    rows = (
        w.d * recent,
        (aa + dd * w.d) * np.stack([old, recent, mark]),
        (aa * w.d + dd) * np.stack([old * recent, np.ones_like(recent), recent * mark]),
    )
    pred = {
        "memory": vote(r),
        "direct": vote(exact),
        "ignore": vote(read(np.zeros_like(mu))),
        "independent": vote(read(mu, True)),
        "none": vote(read(mu, obs=np.zeros_like(y))),
        "recent": vote(c.weights(rows, j, y)),
    }
    pred.update({key: vote(read(val)) for key, val in others.items()})
    return c.report(x, pred, err, dict(route=a.counts(act), **info))


def trial(seed, k, trained, params, n=2048):
    site, new, log = draw(seed, k, n, trained[0])
    p, r, others, x = infer(log, params, site)
    return report(
        seed,
        k,
        n,
        trained,
        new,
        p,
        r,
        others,
        {"agreement": [int((~x).sum()), int(x.sum())]},
    )


def batch(seed):
    trained = c.fit(seed)
    params = train(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
