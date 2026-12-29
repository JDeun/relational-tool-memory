"""Compile fixed evidence into affine version weights before an edit."""

import json

import numpy as np
import rtm_repair_memodaydory_tidewindheron as h
from rtm_repair_memodaydory_tidewindheron import a, c, e, f, g

SEEDS = range(175301001, 175301005)


def coefficients(w, coef, index, y):
    q, d = w.z.q, w.d
    r = a.a.mean(w.z.recent.sum(0), w.z.v)
    alpha, delta = coef[:, index]
    z = y * (alpha + delta * d)
    u = y * (alpha * d + delta)
    base = (1 - q) * r
    l0 = 1 + z * np.choose(index, [0.0, r, 2 * q - 1])
    l1 = z * (index == 0)
    h0 = d * base + u * np.choose(index, [q, 1 - q, -base])
    h1 = d * q + u * np.choose(index, [base, q * r, q])
    return np.array([0.55 * l0 + 0.45 * h0, 0.45 * (l0 - h0)]), np.array(
        [0.55 * l1 + 0.45 * h1, 0.45 * (l1 - h1)]
    )


def apply(line, o):
    return line[0] + line[1] * o


def updated(w, total):
    return a.a.mean(total, w.z.u)


def revisions(w):
    for change in (False, True, False, True):
        record = w.z.old.copy()
        if change:
            record[2] *= -1
        yield w._replace(z=w.z._replace(old=record))


def check(w, coef, idx, y, x, v, parts, model, fuse=None):
    cache = coefficients(w, coef, idx, y)
    for o in (-1, 1):
        assert apply(cache, o).min() >= -2e-12
    full = e.channels(x, model, 1)
    transform = fuse(parts, cache) if fuse is not None else None
    states = []
    err = 0.0
    for ctx in revisions(w):
        o = updated(ctx, ctx.z.old.sum(0))
        mass = apply(cache, o)
        ref = h.explicit(ctx, coef, "memory", idx, y)
        expected = c.mix(full, ref)
        raw = transform(o) if transform is not None else c.mix(parts, mass)
        err = max(
            err,
            float(abs(mass - ref).max()),
            float(abs(raw - np.take_along_axis(expected, v.labels, 1)).max()),
        )
        assert np.all(expected.sum(1) > 0)
        pred = f.vote(v.labels, raw)
        direct = g.wide(full, ref)
        np.testing.assert_array_equal(pred, direct)
        states.append((o, mass, raw, pred, direct))
    for s, t in zip(states[:2], states[2:]):
        for left, right in zip(s, t):
            np.testing.assert_array_equal(left, right)
    assert err < 2e-12
    return states, err


def trial(seed, k, trained, n=2048, fuse=None):
    coef, model = trained
    w, u, _, act, y, x = g.s.observe(g.job(seed, k, n), model[0])
    idx = np.minimum(act, 2)
    v = f.view(x, model, u)
    parts = f.channels(v, model[2])
    states, err = check(w, coef, idx, y, x, v, parts, model, fuse)
    controls = c.controls(w, idx, y, coef)
    controls["recent"] = c.weights(h.channel(w, coef, "recent"), idx, y)
    pred = {key: f.vote(v.labels, c.mix(parts, r)) for key, r in controls.items()}
    first = states[0][-2]
    after = states[1][-2]
    pred.update(memory=first, direct=states[0][-1], corrected=after)
    return c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(act),
            "edits": [
                int((first != after).sum()),
                int((first != after).reshape(-1, 2).any(1).sum()),
            ],
        },
    )


def batch(seed):
    trained = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
