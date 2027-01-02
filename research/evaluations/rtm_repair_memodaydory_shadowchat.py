"""Four marginal signs do not preserve the joint lookup over future cues."""

import json

import numpy as np
import rtm_repair_memodaydory_grebeswift as a

h, f, e = a.h, a.f, a.e
d, c = h.d, h.c
SEEDS = range(89101001, 89101013)


def table(k, w):
    return k[15] @ w


def joint(post, target, g, tab):
    idx = 15 ^ f.index(g)[:, None] ^ d.U[None, :]
    return d.norm(post * tab[idx]) @ target


def product(post, target, values):
    factor = (1 + d.S * values[:, None, :]).prod(-1)
    return d.norm(post * factor) @ target


def alone(post, target, values):
    out = []
    for i in range(4):
        corrected = d.norm(post * (1 + d.S[:, i] * values[:, i, None]))
        out.append(corrected @ target[:, 3 * i : 3 * i + 3])
    return np.column_stack(out)


def trust(m, k, r, g):
    return h.change(e.likelihood(m, k, r, g), initial=a.PRIOR)


def assess(rng, m, rho, k, u, v):
    r, g, _ = e.ledger(rng, u, v)
    w = trust(m, k, r, g)
    dev, x = e.draw(rng, 192, v)
    log = e.log(rng, dev)
    t = e.posterior(m, log)[1]
    target = m.target[e.FLIP]
    tab = table(k, w)
    assert abs(tab.sum() - 1) < 1e-12
    raw = e.predict(m, k, log, x, {"exact": w})["exact"]
    compressed = joint(t, target, x, tab)
    err = float(abs(raw - compressed).max())
    assert err < 1.0e-11
    values = x * rho * (w @ f.R)
    scores = {
        "exact": raw,
        "lookup": compressed,
        "marginal": product(t, target, values),
        "local": alone(t, target, values),
        "ignore": t @ target,
    }

    def sign(z):
        return c.take(z, dev.task) >= 0

    changes = {key: int((sign(z) != sign(raw)).sum()) for key, z in scores.items()}
    assert changes["lookup"] == 0
    return {"scores": h.grade(dev, scores, "exact"), "error": err, "changes": changes}


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = e.train(rng)
    k = f.kernel(rho)
    links = f.links(rng)
    return [assess(rng, m, rho, k, links[i], links[j]) for i, j in h.PATHS]


def study(seeds=SEEDS):
    w = (h.E[0] + h.E[80]) / 2
    tab = table(f.kernel(0.5), w)
    assert (w @ f.R == 0).all() and tab.max() > tab.min()
    result = h.report([trial(s) for s in seeds], seeds, "marginal")
    result["counterexample"] = tab.tolist()
    return result


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
