"""Optimize error of the fused posterior instead of sampling one branch."""

import json

import numpy as np
import rtm_repair_memodaydory_aldercrestrail as c
from rtm_repair_memodaydory_aldercrestrail import a, b, r

SEEDS = range(166701001, 166701005)


def fused(z, net):
    return (r.experts(z) * r.scan(net, r.inputs(z))[0]).sum(1)


def compare(z, net):
    x = r.inputs(z)
    p = r.scan(net, x)[0]
    weights = r.expanded(net, x)
    beta = (r.experts(z) * p).sum(1)
    o, v = a.values(z)
    ref = weights[:, 0] * o + weights[:, 1] * v
    err = max(float(abs(p - weights).max()), float(abs(beta - ref).max()))
    return beta, ref, err


def trial(seed, k, net, prior, model, n=2048):
    w, job, log = c.draw(seed, k, n)
    z = w.obs
    beta, ref, err = compare(z, net)
    rates = {
        "memory": beta,
        "direct": ref,
        "hard": r.router(z, net),
        "previous": r.router(z, prior),
        "soft": fused(z, prior),
        "erase": fused(r.erase(z), net),
        "reverse": fused(r.reverse(w), net),
        "flat": 0.0,
        "recent": a.values(z)[1],
        "dynamic": a.direct(z),
        "prior": a.direct(z._replace(q=w.pi)),
    }
    return c.report(
        job.t,
        model,
        log,
        rates,
        err,
        {
            "disagreement": [
                int((np.sign(beta) != np.sign(rates[k])).sum())
                for k in ("hard", "previous", "dynamic")
            ]
        },
    )


def batch(seed):
    net, stat = r.train(seed, True)
    prior, old = r.train(seed)
    model = b.fit(seed)
    return [
        [stat, old],
        [trial(seed + 100 * k, k, net, prior, model) for k in a.a.CASES],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
