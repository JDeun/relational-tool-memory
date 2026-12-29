"""Infer direction from prior independent deployments, including unseen changes."""

import json

import numpy as np
import rtm_repair_memodaydory_heathwoodswift as f
from rtm_repair_memodaydory_heathwoodswift import a, b, c, e, r

SEEDS = range(167301001, 167301005)
FLIPPED = (False, True, True, False, True, False, False, True)


def history(seed, k, n):
    rng = np.random.default_rng(seed + 12000)
    half = np.arange(8)[:, None] >= 4
    rate = (
        0.9,
        0.1,
        np.where(half, 0.1, 0.9),
        np.where(half, 0.9, 0.1),
        0.9,
        0.1,
        0.5,
        0.5,
    )[k]
    state = rng.choice([-1.0, 1.0], (8, 2 * n))
    signal = state * np.where(rng.random(state.shape) < rate, 1.0, -1.0)
    action = rng.choice([-1.0, 1.0], state.shape)
    response = action * state * np.where(rng.random(state.shape) < 0.8, 1.0, -1.0)
    return signal == action * response


def estimate(match, drift=0.0):
    p = np.full(match.shape[1], 0.5)
    for v in match:
        like = np.where(v, 0.74, 0.26)
        raw = p * like
        p = drift + (1 - 2 * drift) * raw / (raw + (1 - p) * (1 - like))
    return p


def direct(match):
    p = np.where(match, 0.74, 0.26)
    a = p.prod(0)
    return a / (a + (1 - p).prod(0))


def calibrated(w, p):
    return w.obs._replace(q=a.posterior(w.pi, 0.1 + 0.8 * p, w.cue))


def trial(seed, k, net, model, n=2048):
    match = history(seed, k, n)
    p = estimate(match)
    w, job, log = c.draw(seed, 7 if FLIPPED[k] else 2, n)
    z = calibrated(w, p)
    alt = calibrated(w, direct(match))
    act = f.policy(z, net)
    ref = r.expanded(net, f.inputs(alt)).argmax(1)
    assert np.array_equal(act, ref)
    reply = e.Check(w, seed).ask(act)
    beta = f.posterior(z, act, reply)
    control = e.after(*e.stats(alt), ref, reply)
    err = max(float(abs(beta - control).max()), float(abs(z.q - alt.q).max()))
    g, v = e.expected(*e.stats(z))
    optimal = f.cost(g, v).round(12).argmin(1)
    recent = a.values(z)[1]
    last = e.Check(w, seed).ask(np.ones_like(act))
    rates = {
        "memory": beta,
        "direct": control,
        "optimal": f.ask(w, seed, z, optimal),
        "recent": (recent + e.G * last) / (1 + e.G * last * recent),
    }
    for name, t in {
        "two": estimate(match[-2:]),
        "dynamic": estimate(match, 0.15),
        "fixed": 1.0,
        "blind": 0.5,
        "known": float(not FLIPPED[k]),
    }.items():
        view = calibrated(w, t)
        rates[name] = f.ask(w, seed, view, f.policy(view, net))
    return c.report(
        job.t,
        model,
        log,
        rates,
        err,
        {
            "route": np.bincount(act, minlength=3).tolist(),
            "direction": [
                int((p > 0.5 + 1e-12).sum()),
                int((p < 0.5 - 1e-12).sum()),
                int((abs(p - 0.5) <= 1e-12).sum()),
            ],
        },
    )


def batch(seed):
    net, stat = f.train(seed)
    model = b.fit(seed)
    return [stat, [trial(seed + 100 * k, k, net, model) for k in a.a.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
