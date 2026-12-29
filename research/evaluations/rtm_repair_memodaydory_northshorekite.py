"""Use only paired natural reports to validate or reverse an inferred lifetime rule."""

import json

import numpy as np
from rtm_repair_memodaydory_bluebaygull import a, b, d, m, s, t
from rtm_repair_memodaydory_mistfordfinch import r

SEEDS = range(165301001, 165301005)
GRID = np.array([-1.0, 0.0, 1.0])


def config(k):
    return (0.0, 0.05)[k % 2], (0, 1, 2, 0)[k // 2], (0, 1, 2, 2)[k // 2]


def clip(p):
    return np.clip(p, 0.000002, 0.999998)


def link(p, beta):
    return 0.55 + 0.9 * beta * (clip(p) - 0.5)


def calibrate(seed, k, model):
    h, train, _ = config(k)
    params = s.calibrate(seed, h)
    past = s.Snapshot(seed + 24000, 128, 8, h, train)
    log = past.observe()
    obs = b.coordinates(past.t.inv, past.t.x)
    gap = (obs.right - obs.left) % 8
    estimates = clip(m.filter_state(m.odds(log, g=params[1]), params[0]))
    return params, estimates, r.laws(model[2].kernel, 8)[gap]


def likelihood(p, rows):
    old, new = rows.T
    return 0.55 * old + 0.45 * new, 0.9 * (p - 0.5) * (old - new)


def posterior(base, slope):
    scores = np.log(base + GRID[:, None] * slope).sum(1)
    p = np.exp(scores - scores.max())
    return p / p.sum()


def mle(base, slope):
    if not slope.any():
        return 0.0
    lo, hi = -1.0, 1.0
    for _ in range(48):
        w = (lo + hi) * 0.5
        if (slope / (base + w * slope)).sum() > 0:
            lo = w
        else:
            hi = w
    return (hi + lo) * 0.5


def learn(seed, k, model):
    params, p, rows = calibrate(seed, k, model)
    base, slope = likelihood(p, rows)
    w = posterior(base, slope)
    return (*params, float(w @ GRID))


def trial(seed, k, model, n=2048):
    params, prev, rows = calibrate(seed, k, model)
    base, slope = likelihood(prev, rows)
    weights = posterior(base, slope)
    beta = float(weights @ GRID)
    h, _, transfer = config(k)
    job = s.Snapshot(seed, n, 8, h, transfer)
    log = job.observe()
    p = m.filter_state(m.odds(log, g=params[1]), params[0])
    x = job.t
    mass, origin, _, u = b.features(x, model)
    parts = b.channels(x.x, x.inv, model[2].kernel, mass, origin, u).transpose(1, 0, 2)

    def calc(z):
        return s.mix(parts, link(p, z))

    raw = calc(beta)
    direct = sum(w * calc(z) for w, z in zip(weights, GRID))
    err = float(abs(d.norm(raw) - d.norm(direct)).max())
    assert err < 2.0e-12
    pred = {"memory": t.vote(raw), "direct": t.vote(direct)}
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    hard = GRID[np.argmax(weights)]
    ml = mle(base, slope)
    recent = posterior(base[-32:], slope[-32:]) @ GRID
    for key, z in {
        "positive": 1.0,
        "flat": 0.0,
        "hard": hard,
        "continuous": ml,
        "recent": recent,
        "known": (1.0, 0.0, -1.0)[transfer],
    }.items():
        pred[key] = t.vote(calc(z))
    return x.evaluate(
        pred,
        error=err,
        params=[*params, beta, float(hard), float(ml), float(recent)],
        tied=int((abs(p - 0.5) < 1e-12).sum()),
        conflict=int((pred["memory"] != pred["known"]).sum()),
        changed=int((pred["memory"] != pred["flat"]).sum()),
    )


def batch(seed):
    model = b.fit(seed)
    return [0, [trial(seed + 100 * k, k, model) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
