"""Withhold one public probe until the final transition window."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_fernshadowgull as b
from rtm_repair_memodaydory_fernshadowgull import a, j, t

SEEDS = range(176701001, 176701005)


def draw(seed, k, n, coef):
    rng = np.random.default_rng(seed + 16000)
    old = rng.choice(a.f.SIG, 2 * n)
    late = np.where(rng.random(2 * n) < 0.25, -old, old)
    flag = rng.integers(2, size=2 * n)
    now = np.where(rng.random(2 * n) < b.RATES[k // 2, flag], -late, late)
    log = t.probes(rng, old, 6, coef), t.probes(rng, late, 1, coef)
    early = t.probes(copy.deepcopy(rng), late, 1, coef)
    check = t.probes(rng, now, 1, coef)
    return now, flag, log, early, check


def norm(z):
    return z / z.sum(1, keepdims=True)


def infer(flag, log, early, check, params):
    prior, ref, _, info = b.infer(log, flag, params)
    before = b.infer((log[0], np.concatenate([log[1], early])), flag, params)[0]
    post = a.i.update(prior, check)
    direct = norm(ref * check.prod(0))
    base = j.predict(log, params[0][0])

    def mean(p):
        return a.i.update(p, check) @ a.f.SIG

    others = {
        "early": before @ a.f.SIG,
        "pooled": mean(b.advance(base, np.full(len(flag), params[1][0]))),
        "stale": mean(base),
        "swap": mean(b.advance(base, np.array(params)[2:, 0][1 - flag])),
        "one": a.f.filter3(check, 0),
        "two": a.f.filter3(np.concatenate([log[1], check]), 0),
    }
    return post, direct, others, info


def trial(seed, k, trained, params, n=2048):
    now, *rest = draw(seed, k, n, trained[0])
    return a.report(seed, k, n, trained, now, *infer(*rest, params))


def batch(seed):
    trained = a.c.fit(seed)
    params = b.training(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
