"""Separate a stationary stream from global, sparse and shifted telemetry changes."""

import json

import numpy as np
import rtm_repair_memodaydory_polarjay as r

d, c, w = r.d, r.c, r.w
SEEDS = range(69501001, 69501013)
KEY = np.array([2, 1])
NAMES = ("old", "new", "hide", "residual", "local")


def slot(o):
    u, v, _ = w.flags(o)
    return 2 * u + v


def alter(rng, o, flip, noise):
    seq = o.events.copy()
    seq[:, :, 2] ^= rng.random(seq.shape[:2]) < 0.03
    seq[:, :, 2] ^= flip[:, None]
    seq[noise, :, 2] = rng.integers(2, size=(int(noise.sum()), 2))
    return o._replace(events=seq)


def sample(rng, profile, n):
    mode, k = profile
    o, z = w.panel(rng, 3 if mode == 4 else 0, n)
    j = slot(o)
    flip = [
        np.zeros(n, bool),
        np.ones(n, bool),
        j == k,
        np.zeros(n, bool),
        (j == 1) | (j == 2),
    ][mode]
    return alter(rng, o, flip, (mode == 3) & (j == k)), z


def train(rng):
    o, z = sample(rng, (0, 0), 4096)
    return d.fit(o, z, w.log(o, z, rng.random(len(o.x)), 0.1))


def fit(m, o, confirmed):
    x = d.design(o)
    old = m[0][0]
    y = np.eye(4)[confirmed]
    diff = y - c.norm(x @ old)
    k = slot(o)
    return (
        c.ridge(x, y),
        c.ridge(x, diff),
        np.stack([c.ridge(x[k == j], diff[k == j]) for j in range(4)]),
    )


def options(m, params, o):
    fresh, g, l = params
    x = d.design(o)
    old = m[0][0]
    p = c.norm(x @ old)
    return np.stack(
        (
            p,
            c.norm(x @ fresh),
            c.norm(r.hide(o) @ old),
            c.norm(p + x @ g),
            c.norm(p + np.einsum("bi,bij->bj", x, l[slot(o)])),
        ),
        1,
    )


def select(scores, truth, k):
    losses = ((scores - np.eye(4)[truth][:, None, :]) ** 2).sum(2)
    global_id = losses.sum(0).argmin()
    means = np.stack(
        [
            losses[k == i].mean(0) if (k == i).any() else np.zeros(len(NAMES))
            for i in range(4)
        ]
    )
    best = means.argmin(1)
    return {
        "one": np.full(4, global_id),
        "discover": best,
        "cautious": np.where(means[:, 0] - means.min(1) >= 0.01, best, 0),
    }


def discover(rng, m, profile):
    o, z = sample(rng, profile, 256)
    params = fit(m, o, z.change @ KEY)
    v, t = sample(rng, profile, 256)
    return params, select(options(m, params, v), t.change @ KEY, slot(v))


def priors(m, system, o):
    params, choice = system
    x = options(m, params, o)
    out = {name: x[:, i] for i, name in enumerate(NAMES)}
    for k, ids in choice.items():
        out[k] = x[np.arange(len(x)), ids[slot(o)]]
    return out


def plan(m, o, priors):
    freq = m[0][1][d.strata(o)]
    link = d.links(o, m[1])
    out = {}
    for name, p in priors.items():
        j = p[:, None, None, :] * freq
        out[name] = (d.choose(d.quality(j, link)), j)
    return out, link


def execute(o, z, plans, link, force=None):
    outcomes = {}
    for key, (a, j) in plans.items():
        choice = a if force is None else force
        y = w.probe(o, z, choice)
        outcomes[key] = (choice, *d.predict(j, link, choice, y))
    return outcomes


def grade(o, z, out, base="old", mask=None):
    y = w.fire(o, z)
    key = np.column_stack((y, y @ KEY))
    change = z.change @ KEY
    a, b, _ = out[base]
    good = b[:, 2] == key[:, 2]
    valid = np.ones(len(y), bool) if mask is None else mask
    result = {}
    for name, (action, pred, cause) in out.items():
        hit = pred == key
        pair = hit[:, 2]
        result[name] = (
            np.column_stack(
                [hit, cause == change, pair & ~good, good & ~pair, a != action, action]
            )[valid]
            .sum(0)
            .tolist()
        )
    return result


def group(rng, m, mode):
    profile = mode, int(rng.integers(4))
    system = discover(rng, m, profile)
    o, z = sample(rng, profile, 256)
    plans, l = plan(m, o, priors(m, system, o))
    out = execute(o, z, plans, l)
    return {
        "scores": grade(o, z, out),
        "choice": {k: v.tolist() for k, v in system[1].items()},
        "specific": grade(o, z, out, mask=slot(o) == profile[1])
        if mode in (2, 3)
        else {},
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m = train(rng)
    return [group(rng, m, i) for i in range(5)]


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
