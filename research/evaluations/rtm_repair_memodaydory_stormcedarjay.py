"""Certify a unique winner before reading the current reports."""

import json

import numpy as np
import rtm_repair_memodaydory_limegrovehawk as t
from rtm_repair_memodaydory_limegrovehawk import a

SEEDS = range(180501001, 180501005)
EPS = 6e-12


def rates(w, coef, act, enabled):
    m, p, q = a.h.channel(w, coef, "memory")
    j = np.arange(len(m))
    pp = p[act, j] * enabled
    qq = q[act, j] * enabled
    return np.stack([0.55 + 0.45 * (m + y * qq) / (1 + y * pp) for y in (-1, 1, 0)])


def cases(u, log, model, z):
    adjusted = u / (1 + z * (1 - u))
    for mode, p in enumerate(a.j.source(log, model[1])):
        for delta in range(-2, 3):
            v = a.f.View(
                None,
                np.full(len(u), delta),
                np.full(len(u), 2 + mode * delta),
                p,
                adjusted,
            )
            yield a.f.channels(v, model[2])


def test(raw):
    top = raw.argmax(-1)
    m = np.partition(raw, -2, axis=-1)
    sure = m[..., -1] - m[..., -2] > EPS * raw.sum(-1)
    return top, sure


def combine(safe, stable):
    ok = safe.reshape(-1, 2).all(1)
    return np.repeat(ok, 2) & stable


def certificate(r, terms):
    safe = np.ones(r.shape[1], bool)
    stable = safe.copy()
    for x, y in terms:
        raw = r[:, :, None] * x + (1 - r[:, :, None]) * y
        first, valid = test(raw)
        safe &= valid[:2].all(0)
        stable &= valid[2] & (first == first[2]).all(0)
    return combine(safe, stable)


def gate(z):
    def rule(w, u, log, model, coef):
        loc = t.full(w, u, log, model, coef)
        r = rates(w, coef, loc, t.active(u, log[2]))
        skip = certificate(r, cases(u, log, model, z))
        return np.where(skip, 3, loc)

    return rule


def trial(seed, k, trained, z, n=2048):
    row = t.trial(seed, k, trained, z, n, gate, {"gain": t.gate(z)})
    assert row["info"]["drift"][0] == 0
    return row


def batch(seed):
    trained = a.c.fit(seed)
    params = t.fit(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params[1]) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
