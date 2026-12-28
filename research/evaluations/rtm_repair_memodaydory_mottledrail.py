"""Integrate the two chosen measurements per device before updating regime beliefs."""

import json

import numpy as np
import rtm_repair_memodaydory_sandtern as e

f, p, d, c = e.f, e.p, e.d, e.c
SEEDS = range(85901001, 85901017)
PATHS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 0), (2, 1), (6, 6), (7, 7), (0, 6), (1, 7))


def normalize(x):
    v = np.exp(x - x.max())
    return v / v.sum()


def likelihood(models, rec, blind=False):
    net = models[0]
    s = (
        np.broadcast_to(net.prior, (len(rec.y), len(net.prior)))
        if blind
        else d.posterior(net, rec.hist)
    )
    return np.log(np.stack([p.h.raw(m, s, rec[1:]).sum(1) for m in models], 1))


def update(left, right, hazard=0.5):
    prior = normalize(np.log(f.PRIOR) + left.sum(0))
    transition = (1 - hazard) * prior + hazard * f.PRIOR
    return normalize(np.log(transition) + right.sum(0))


def records(rng, m, n, models):
    events = [p.log(p.draw(rng, 24, i)) for i in (m, n)]
    first, second = [likelihood(models, event) for event in events]
    hidden = update(*(likelihood(models, event, True) for event in events), hazard=0)
    return {
        "fixed": np.array([1.0, 0.0, 0.0]),
        "mix": f.PRIOR,
        "blind": hidden,
        "all": update(first, second, 0),
        "recent": update(first, second, 1),
        "switch": update(first, second),
    }


def test(rng, models, mode, beliefs):
    ep = p.draw(rng, 256, mode)
    log = p.log(ep)
    s = d.posterior(models[0], log.hist)
    v, prob = e.evaluate(models, s, log)
    out = {key: e.average(w, v, prob) for key, w in beliefs.items()}
    return {
        "scores": c.grade(ep.dev, ep.dev.task, out, "fixed"),
        "weights": {k: w.round(8).tolist() for k, w in beliefs.items()},
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    models = p.hypotheses(p.train(rng))
    return [test(rng, models, n, records(rng, m, n, models)) for m, n in PATHS]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
