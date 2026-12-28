"""An exchangeable prior for polarity sharing across conditions."""

import json

import numpy as np
import rtm_repair_memodaydory_saffronknot as e

h, f = e.h, e.f
SEEDS = range(88901001, 88901025)


def shared():
    v = np.ones(81)
    for j in range(4):
        v *= (0.5 + (f.R[:, :j] == f.R[:, j, None]).sum(1)) / (1.5 + j)
    assert abs(v.sum() - 1) < 1e-13
    return v


PRIOR = shared()
SAME = h.unit(np.array((f.R == f.R[:, :1]).all(1), float))


def variants(pre, full):
    return {
        "shared": h.change(full, initial=PRIOR),
        "constant": h.change(full, 0, PRIOR),
        "short": h.change(full[-12:], 0, PRIOR),
        "equal": h.change(full, initial=SAME),
        "natural": h.change(pre, initial=PRIOR),
    }


def assess(rng, m, k, a, b):
    r, g, cut = e.ledger(rng, a, b)
    w, t = e.beliefs(m, k, r, g)
    old = f.evidence(e.posterior(m, r)[0], g, k)
    w.update(variants(old, e.likelihood(m, k, r, g)))
    w["oracle"] = h.one(b)
    v, obs = e.draw(rng, 192, b)
    z = e.predict(m, k, e.log(rng, v), obs, w)
    return {"scores": h.grade(v, z), "cut": cut, "distinguished": t}


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = e.train(rng)
    k = f.kernel(rho)
    links = f.links(rng)
    return [assess(rng, m, k, links[i], links[j]) for i, j in h.PATHS]


def study(seeds=SEEDS):
    return h.report([trial(s) for s in seeds], seeds, "shared")


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
