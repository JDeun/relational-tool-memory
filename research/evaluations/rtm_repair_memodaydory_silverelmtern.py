"""Adjudicate stale, irrelevant and reversed markers on separate installations."""

import json

import numpy as np
import rtm_repair_memodaydory_fernshadowgull as b

SEEDS = range(179501001, 179501005)


def calibration(seed, k, coef, params, n=256):
    rng = np.random.default_rng(seed + 14000)
    now, flag, log = b.device(rng, n, b.RATES[k // 2], coef)
    obs = b.t.probes(rng, now, 1, coef)[0] * 0.5
    p = b.j.predict(log, params[0][0])
    return flag, (p * obs).sum(1), (p[:, ::-1] * obs).sum(1)


def posterior(x, z, r):
    ll = np.log(x + (z - x) * r).sum(1)
    weight = np.exp(ll - ll.max())
    return weight / weight.sum()


def estimates(flag, x, z, params):
    fixed = np.asarray(params)[2:, 0]
    rates = np.array([fixed, [0.5, 0.5], fixed[::-1]])
    weight = posterior(x, z, rates[:, flag])
    local = [b.a.solve(x[flag == i], z[flag == i])[0] for i in range(2)]
    return (
        rates,
        weight,
        {
            "fixed": fixed,
            "swap": fixed[::-1],
            "local": np.array(local),
            "pooled": np.full(2, params[1][0]),
        },
    )


def fresh(seed, k, coef, params, n):
    now, flag, log = b.device(
        np.random.default_rng(seed + 16000), 2 * n, b.RATES[k // 2], coef
    )
    return now, flag, b.j.predict(log, params[0][0]), b.j.explicit(log, params[0][0])


def alternatives(other, p, flag):
    mu = p @ b.a.f.SIG
    return {key: mu * (1 - 2 * r[flag]) for key, r in other.items()}


def trial(seed, k, trained, params, n=2048):
    rates, weight, other = estimates(*calibration(seed, k, trained[0], params), params)
    now, flag, p, ref = fresh(seed, k, trained[0], params, n)
    mean = weight @ rates
    post = b.advance(p, mean[flag])
    direct = sum(a * b.advance(ref, r[flag]) for a, r in zip(weight, rates))
    return b.a.report(
        seed,
        k,
        n,
        trained,
        now,
        post,
        direct,
        alternatives(other, p, flag),
        {"value": mean.tolist(), "weight": weight.tolist()},
    )


def batch(seed):
    trained = b.a.c.fit(seed)
    params = b.training(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
