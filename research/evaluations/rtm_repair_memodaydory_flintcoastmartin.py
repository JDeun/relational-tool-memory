"""Use four reference checks and four deployment checks for transfer."""

import json

import numpy as np
import rtm_repair_memodaydory_driftmeadowkite as h
import rtm_repair_memodaydory_highcedartern as transfer
import rtm_repair_memodaydory_tidewindheron as replay
from rtm_repair_memodaydory_driftmeadowkite import a, c, d, e, f, s, t

SEEDS = range(173901001, 173901005)


def train(seed, coef, n=8192):
    rng = np.random.default_rng(seed + 18000)
    beta = []
    for site in range(3):
        old, actual = transfer.deploy(rng, site, n)
        lik = f.evidence(h.fixture(rng, old, 4), coef)
        mean, j, b = h.fixture(rng, actual, 1)
        alpha, delta = coef[:, j[0]]
        v = f.filter3(lik) * mean[0] * delta
        beta.append(float(np.clip(v @ (b[0] - alpha) / (v @ v), -1.0, 1.0)))
    return beta


def update(p, lik):
    for y in lik:
        p = p * y
        p /= p.sum(1, keepdims=True)
    return p


def prior(lik, beta):
    mu = f.filter3(lik)
    # A scalar gives the mean but not the null probability. Track all three.
    p = np.full(lik.shape[1:], 1 / 3.0)
    for obs in lik:
        p = 0.9 * update(p, [obs]) + 0.1 / 3
    assert abs(p @ f.SIG - mu).max() < 2e-12
    return 0.75 * transfer.transfer(p, beta) + 0.25 / 3


def explicit(lik, target, beta):
    p = 0.75 * transfer.transfer(h.posterior(lik), beta) + 0.25 / 3
    raw = p * target.prod(0)
    return raw / raw.sum(1, keepdims=True)


def trial(seed, k, trained, beta, n=2048):
    coef, model = trained
    rng = np.random.default_rng(seed + 16000)
    site = (0, 1, 2, 0)[k // 2]
    old, actual = transfer.deploy(rng, site, 2 * n)
    if k >= 6:
        actual = -actual
    lik = f.evidence(h.fixture(rng, old, 4), coef)
    target = f.evidence(h.fixture(rng, actual, 4), coef)
    p = prior(lik, beta[site])
    post = update(p, target)
    ref = explicit(lik, target, beta[site])
    mu = post @ f.SIG
    task = e.Cycle(seed, k, n, f.shift.orient(d.COEF, actual), step=1, size=8)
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
    old0, recent = a.a.values(w.z)
    mark = 2 * w.z.q - 1
    aa, dd = f.shift.orient(coef, mu)
    rows = (
        w.d * recent,
        (aa + dd * w.d) * np.stack([old0, recent, mark]),
        (aa * w.d + dd)
        * np.stack([old0 * recent, np.ones_like(recent), recent * mark]),
    )
    rec = c.weights(rows, j, y)
    check = sum(
        ref[:, ix] * replay.explicit(w, coef * np.array([[1], [sign]]), "recent", j, y)
        for ix, sign in enumerate(f.SIG)
    )
    err = max(err, float(abs(check - np.asarray(rec)).max()))
    pred = {
        "memory": vote(r),
        "direct": vote(exact),
        "target": vote(read(f.filter3(target, 0))),
        "prior": vote(read(p @ f.SIG)),
        "pool": vote(read(f.filter3(np.concatenate([lik, target]), 0))),
        "fixed": vote(read(np.ones_like(mu))),
        "ignore": vote(read(np.zeros_like(mu))),
        "independent": vote(read(mu, True)),
        "none": vote(read(mu, obs=np.zeros_like(y))),
        "recent": vote(rec),
    }
    return c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(act),
            "orientation": [
                int((mu < -0.5).sum()),
                int((abs(mu) <= 0.5).sum()),
                int((mu > 0.5).sum()),
            ],
            "switches": [
                int(((p @ f.SIG) * mu < 0).sum()),
                int((pred["prior"] != pred["memory"]).sum()),
            ],
        },
    )


def batch(seed):
    trained = c.fit(seed)
    beta = train(seed, trained[0])
    return [beta, [trial(seed + 100 * k, k, trained, beta) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
