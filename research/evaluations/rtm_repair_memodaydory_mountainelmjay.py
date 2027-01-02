"""Choose the last reference intervention by expected information."""

import json

import numpy as np
import rtm_repair_memodaydory_fernshadowgull as b
from rtm_repair_memodaydory_fernshadowgull import a, j, t

SEEDS = range(176901001, 176901005)


def entropy(p):
    return -p * np.log(p) - (1 - p) * np.log1p(-p)


def gain(p, m, coef):
    alpha, delta = coef[:, :, None, None]
    r = (1 + alpha + delta * m[:, None] * a.f.SIG) * 0.5
    return entropy((p * r).sum(2)) - (p * entropy(r)).sum(2)


def fixture(seed, k, n, coef):
    rng = np.random.default_rng(seed + 16000)
    z = rng.choice(a.f.SIG, 2 * n)
    prev = np.where(rng.random(2 * n) < 0.25, -z, z)
    flag = rng.integers(2, size=2 * n)
    now = np.where(rng.random(2 * n) < b.RATES[k // 2, flag], -prev, prev)
    log = t.probes(rng, z, 6, coef), t.probes(rng, prev, 1, coef)
    rng = np.random.default_rng(seed + 14000)
    m = rng.choice([-0.9, 0.9], 2 * n)
    state = np.where(rng.random(2 * n) < (1 + m) / 2, 1, -1)
    code = rng.choice([-1.0, 1.0], 2 * n)
    uniform = rng.random(2 * n)

    def send(index):
        alpha, delta = a.d.COEF[:, index]
        reply = code * np.where(
            uniform < (1 + alpha + delta * state * now) * 0.5, 1.0, -1.0
        )
        return code * reply

    return now, flag, log, m, send, rng.integers(3, size=2 * n)


def trial(seed, k, trained, params, n=2048):
    coef = trained[0]
    now, flag, log, m, send, random = fixture(seed, k, n, coef)
    prior, ref, _, info = b.infer(log, flag, params)
    avg = b.advance(j.predict(log, params[0][0]), np.full(len(flag), params[1][0]))
    value = gain(prior, m, coef)
    action = value.argmax(0)

    def ask(index):
        obs = send(index)
        return a.f.evidence((m[None], index[None], obs[None]), coef)

    lik = ask(action)
    p = a.i.update(prior, lik)
    full = ref * lik[0]
    full /= full.sum(1, keepdims=True)
    choices = {
        "random": random,
        "old": np.zeros_like(action),
        "new": np.ones_like(action),
        "mark": np.full_like(action, 2),
    }
    other = {key: a.i.update(prior, ask(idx)) @ a.f.SIG for key, idx in choices.items()}
    other["pooled"] = a.i.update(avg, ask(gain(avg, m, coef).argmax(0))) @ a.f.SIG
    info["selection"] = np.bincount(action, minlength=3).tolist()
    info["value"] = [
        float(value.max(0).sum()),
        float(value[random, np.arange(len(m))].sum()),
        *value.sum(1).tolist(),
    ]
    return a.report(seed, k, n, trained, now, p, full, other, info)


def batch(seed):
    trained = a.c.fit(seed)
    params = b.training(seed, trained[0])
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
