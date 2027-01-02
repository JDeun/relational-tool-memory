"""A single opportunity to reconsider the sign of the historical relation."""

import json

import numpy as np
import rtm_repair_memodaydory_northshorekite as gate
from rtm_repair_memodaydory_northshorekite import a, b, d, m, r, s, t

SEEDS = range(165701001, 165701005)


def sample(rng, n, h, transfer, params, model):
    past = s.Snapshot(rng, n, 8, h, transfer)
    log = past.observe()
    obs = b.coordinates(past.t.inv, past.t.x)
    gap = (obs.right - obs.left) % 8
    p = gate.clip(m.filter_state(m.odds(log, g=params[1]), params[0]))
    base, slope = gate.likelihood(p, r.laws(model[2].kernel, 8)[gap])
    return np.log(base + gate.GRID[:, None] * slope).sum(1)


def soft(scores):
    x = np.exp(scores - scores.max())
    return x / x.sum()


def calibrate(seed, k, model):
    h, recent, _actual = gate.config(k)
    params = s.calibrate(seed, h)
    rng = np.random.default_rng(seed + 24000)
    left = sample(rng, 112, h, 0, params, model)
    right = sample(rng, 16, h, recent, params, model)
    old = soft(left)
    start = 0.5 * old + 0.5 / 3.0
    post = soft(right + np.log(start))
    T = 0.5 * np.eye(3) + 0.5 / 3.0
    joint = np.exp(left[:, None] - left.max()) * T * np.exp(right - right.max())
    check = joint.sum(0) / joint.sum()
    err = float(abs(post - check).max())
    grid = gate.GRID
    rates = {
        key: float(v @ grid)
        for key, v in {
            "memory": post,
            "old": old,
            "recent": soft(right),
            "pool": soft(left + right),
            "discount": soft(left / 8 + right),
        }.items()
    }
    return params, rates, post, err


def generate(seed, k, model, n):
    h, _, transfer = gate.config(k)
    params, rates, post, err = calibrate(seed, k, model)
    job = s.Snapshot(seed, n, 8, h, transfer)
    log = job.observe()
    p = m.filter_state(m.odds(log, g=params[1]), params[0])
    x = job.t
    mass, origin, _, u = b.features(x, model)
    parts = b.channels(x.x, x.inv, model[2].kernel, mass, origin, u).transpose(1, 0, 2)

    def calc(z):
        return s.mix(parts, gate.link(p, z))

    raw = calc(rates["memory"])
    direct = sum(w * calc(z) for w, z in zip(post, gate.GRID))
    err = max(err, float(abs(d.norm(raw) - d.norm(direct)).max()))
    assert err < 2.0e-12
    pred = {
        key: t.vote(calc(z))
        for key, z in dict(
            **rates, positive=1.0, flat=0.0, known=(1.0, 0.0, -1.0)[transfer]
        ).items()
    }
    pred["direct"] = t.vote(direct)
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    return x, pred, err, [*params, *rates.values()]


def trial(seed, k, model, n=2048):
    x, pred, err, params = generate(seed, k, model, n)
    return x.evaluate(
        pred,
        error=err,
        params=params,
        tied=int((pred["memory"] != pred["old"]).sum()),
        conflict=int((pred["memory"] != pred["recent"]).sum()),
        changed=int((pred["memory"] != pred["flat"]).sum()),
    )


def batch(seed):
    model = b.fit(seed)
    return [0, [trial(seed + 100 * k, k, model) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
