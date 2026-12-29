"""Reserve two of eight checks until just before prediction."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_lilacgrovehawk as j
from rtm_repair_memodaydory_lilacgrovehawk import a, c

SEEDS = range(176301001, 176301005)


def probes(rng, sign, steps, coef):
    return a.f.evidence(a.h.fixture(rng, sign, steps), coef)


def likelihood(log):
    return np.prod(log * 0.5, axis=0)


def estimate(log, lik):
    _, late, full, s = c.options(log)
    mix = [
        a.solve(*[(v[mask] * lik[mask]).sum(1) for v in (late, full)])
        for mask in (~s, s)
    ]
    old = likelihood(log[0]) / 3
    now = likelihood(log[1]) * lik
    return [a.solve((old * now).sum(1), (old[:, ::-1] * now).sum(1)), mix]


def training(seed, coef, n=32768, first=6):
    rng = np.random.default_rng(seed + 22000)
    z = rng.choice(a.f.SIG, n)
    late = np.where(rng.random(n) < 0.25, -z, z)
    log = probes(rng, z, first, coef), probes(rng, late, 8 - first, coef)
    return estimate(log, probes(rng, late, 1, coef)[0] * 0.5)


def simulate(seed, k, n, coef, first=6):
    rng = np.random.default_rng(seed + 16000)
    z = rng.choice([-1.0, 1.0], 2 * n)
    early = -z if k // 2 == 1 else z
    late = -early if k // 2 == 2 else early
    now = -late if k // 2 == 3 else late
    old = probes(rng, early, first, coef)
    before = probes(copy.deepcopy(rng), early, 8 - first, coef)
    after = probes(rng, late, 8 - first, coef)
    return now, (old, after), before


def infer(log, before, params):
    base, _, other, info = c.infer(log, params[1])
    other.update(
        blend=base @ a.f.SIG, early=a.f.filter3(np.concatenate([log[0], before]), 0)
    )
    w = params[0][0]
    return j.predict(log, w), j.explicit(log, w), other, info


def trial(seed, k, trained, params, n=2048):
    now, log, before = simulate(seed, k, n, trained[0])
    return a.report(seed, k, n, trained, now, *infer(log, before, params))


def batch(seed):
    trained = a.c.fit(seed)
    params = training(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
