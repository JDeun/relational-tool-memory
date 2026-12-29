"""Bound the coupled correction before opening a joint prediction."""

import json

import numpy as np
import rtm_repair_memodaydory_paleharborrobin as i
from rtm_repair_memodaydory_paleharborrobin import c, f, g, h

SEEDS = range(177101001, 177101005)


def gap(p):
    top = np.partition(p, -2, axis=1)[:, -2:]
    one = top[:, 1]
    diff = one - top[:, 0]
    return np.minimum(diff[::2] * one[1::2], diff[1::2] * one[::2])


def changes(w, idx, y, coef):
    return 0.45 * y * coef[1, idx] * (1 - w.d * w.d)


def correction(w, idx, sel, scale):
    obs = type(w.z)(*(v[..., sel] for v in w.z))
    old, recent = g.a.a.values(obs)
    q = obs.q
    cross = np.choose(
        idx[sel],
        [
            q + (1 - q) * old * recent,
            1 - q + q * old * recent,
            q * old - (1 - q) * recent,
        ],
    )
    return scale[sel] * cross


def bound(parts, r, u, scale):
    x, z = parts.sum(2)
    mass = r[0] * x + r[1] * z
    lo = mass - abs(scale) * abs(x - z)
    distance = u * abs(scale) * (r[0] + r[1]) * x * z
    return np.where(lo > 0, distance / (mass * np.where(lo > 0, lo, 1.0)), 1.0)


def selective(v, parts, r, w, idx, y, coef, rule=None):
    raw = c.mix(parts, r)
    p = f.b.d.norm(raw)
    scale = changes(w, idx, y, coef)
    if rule is None:
        radius = bound(parts, r, v.u, scale)
        skip = gap(p) > 2 * (radius[::2] + radius[1::2]) + 2e-12
    else:
        skip = rule(v, parts, r, p, w, idx, scale)
    mask = np.repeat(~skip, 2)
    delta = correction(w, idx, mask, scale)
    raw[mask] += delta[:, None] * (parts[0, mask] - parts[1, mask])
    return f.vote(v.labels, raw), skip, raw


def trial(seed, k, trained, params, n=2048, rule=None):
    coef, model = trained
    w, u, _, act, y, x = i.s.observe(g.job(seed, k, n), model[0])
    idx = np.minimum(act, 2)
    adj = i.adjust(f.view(x, model, u), params[1])
    parts = f.channels(adj, model[2])
    ind = c.weights(h.channel(w, coef, "independent"), idx, y)
    out, skip, raw = selective(adj, parts, ind, w, idx, y, coef, rule)
    full = i.e.channels(x, model, 1)
    weights, ref, err = c.validate(full, w, idx, y, coef)
    base = c.mix(full, ind)
    shifted = i.shift(base, full, weights[0] - ind[0])
    pub = i.e.g.general(x.x)

    def calibrate(val, b=params[1]):
        return i.q.norm(val, u, pub, b)

    names = np.broadcast_to(np.arange(x.size), ref.shape)

    def vote(val):
        return g.winner(names, calibrate(val))

    p = calibrate(base, params[3])
    initial = g.winner(names, p)
    final, other = i.boundary.rank(calibrate(ref), pub, initial)
    _, alt = i.boundary.rank(p, pub, final)
    same = vote(base)
    pred = {
        "memory": out,
        "direct": final,
        "output": vote(shifted),
        "dense": f.vote(adj.labels, c.mix(parts, weights)),
        "independent": initial,
        "same": same,
        "cross": i.boundary.gate(pub, final, alt),
        "fixed": i.boundary.gate(pub, initial, other),
    }
    controls = c.controls(w, idx, y, coef)
    controls["recent"] = c.weights(h.channel(w, coef, "recent"), idx, y)
    for key in ("erase", "reverse", "none", "recent"):
        pred[key] = vote(c.mix(full, controls[key]))
    for key in ("dense", "direct", "output"):
        np.testing.assert_array_equal(out, pred[key])
    diff = (same != final).reshape(-1, 2).any(1)
    assert not (skip & diff).any()
    target = c.mix(parts, weights)
    err = max(
        err,
        float(abs(ref - shifted).max()),
        float(abs(raw - target)[np.repeat(~skip, 2)].max(initial=0.0)),
    )
    split = i.boundary.decompose(same, final, pub)
    info = {
        "route": i.a.counts(act),
        "work": [int(v.sum()) for v in (skip, ~skip, diff)],
        "split": [int(z.sum()) for z in split],
    }
    return c.report(x, pred, err, info)


def batch(seed):
    trained = c.fit(seed)
    params = i.calibrate(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
