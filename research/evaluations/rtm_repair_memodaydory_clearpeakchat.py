"""Select an intervention by summing over unseen names, contexts and replies."""

import json
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_quartzbankrobin as v
from rtm_repair_memodaydory_pinebrookmartin import b
from rtm_repair_memodaydory_quartzbankrobin import c, f, h

SEEDS = range(178101001, 178101005)


def source(history, base):
    inv, records, size = history
    log = b.align(inv, records)
    agree, distinct, follow = b.q.flags(log)
    z = b.e.kernel(base, 5).sum(2)[f.gap(log, size)]
    ll = np.log(z[:, :, 0] / z[:, :, 1])
    extra = np.where(
        follow, np.log(base.high / base.low), np.log((1 - base.high) / (1 - base.low))
    )
    ll += np.where(distinct & agree, (1.0 - 2.0 * log.side) * extra, 0.0)
    stats = b.d.stats(log, ll)
    return [
        b.d.prob(base, SimpleNamespace(mode=np.full(len(inv), x), reset=False), stats)
        for x in (0, 1)
    ]


def values(w, u, history, model, coef, kind):
    rows = h.channel(w, coef, kind)
    weights = np.array(list(v.branches(rows)))
    if kind == "memory":
        ref = np.array(
            [
                [
                    h.explicit(w, coef, kind, np.full(len(u), q), np.full(len(u), z))
                    for q in range(3)
                ]
                for z in (-1.0, 1.0)
            ]
        ).transpose(0, 2, 1, 3)
        assert abs(ref - weights).max() < 2e-12
    probs = (
        source(history, model[1]) if kind != "neutral" else [np.full(len(u), 0.5)] * 2
    )
    score = np.zeros((3, len(u)))
    total = np.zeros_like(score)
    for mode, p in enumerate(probs):
        for delta in range(-2, 3):
            view = f.View(
                None, np.full(len(u), delta), np.full(len(u), 2 + mode * delta), p, u
            )
            a, b0 = f.channels(view, model[2])
            mass = weights[:, 0, :, :, None] * a + weights[:, 1, :, :, None] * b0
            score += 0.25 * mass.max(3).sum(0)
            total += 0.25 * mass.sum((0, 3))
    assert np.abs(total - 1.0).max() < 2e-12
    return score


def policy(kind):
    def apply(w, u, log, model, coef):
        score = values(w, u, log, model, coef, kind)
        return (score >= score.max(0) - 1e-12).argmax(0)

    return apply


def trial(seed, k, trained, n=2048):
    other = {
        "version": v.selector,
        "random": "random",
        "simple": policy("independent"),
        "neutral": policy("neutral"),
        "old": 0,
        "new": 1,
        "mark": 2,
    }
    return v.trial(seed, k, trained, n, policy("memory"), other)


def batch(seed):
    trained = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
