"""Separate changes in reporting reliability from changes to the tool itself."""

import json

import numpy as np
import rtm_repair_memodaydory_cobaltjay as g

d = g.d
SEEDS = range(60401001, 60401017)
RATE = 1 / 32


def hidden(rng, e, n):
    t = np.arange(n)
    if e == 0:
        return np.zeros(n, bool)
    if e == 1:
        return t >= 32
    if e == 2:
        return (t >= 32) & (t < 48)
    return np.logical_xor.accumulate(np.r_[False, rng.random(n - 1) < 0.125])


def prepare(rng, e, n=96):
    states = hidden(rng, e, n)
    data, meta = zip(
        *(g.generate(rng, (6, 0.5, 0.6, 0.5, s)) for s in states), strict=True
    )
    z = g.raw(data)
    tags = np.stack([t for _, t in data])
    r = np.stack([g.prior(g.RISK[tags ^ i]) for i in (0, 1)], 1)
    joint = z[:, None] * r[:, :, :, None]
    flat = d.norm(z * d.PRIOR[None, :, None])
    ix = d.next_index(flat, "find", np.zeros((n, 8), bool))
    loc, label = map(np.stack, zip(*meta, strict=True))
    return (joint, flat, ix), (states, loc, label)


def check(ix, yes):
    return ((np.arange(9)[None, :] == ix[:, None]) == yes[:, None])[:, :, None]


def forecast(mass, rate, init=0.1):
    a = init
    history = []
    for u, v in mass:
        history.append(a)
        p = (a * v) / ((1 - a) * u + a * v)
        a = rate + (1.0 - 2 * rate) * p
    return np.array(history)


def mix(joint, prior):
    q = np.stack((1 - prior, prior), 1)
    w = joint * q[:, :, None, None]
    p = d.norm(w.sum(1))
    state = w.sum((2, 3))
    return p, state[:, 1] / state.sum(1)


def scores(p, est, ix, outcome, key):
    states, loc, label = key
    top = d.next_index(p, "find", np.zeros((len(p), 8), bool))
    old = d.decide(p.sum(1))
    post = d.update(p, ix, outcome)
    h = d.grade(post, old, label)
    points = np.column_stack(
        (
            top == loc,
            d.grade(p, old, label)[:, :2],
            h,
            (est - states) ** 2,
            (est > 0.5) == states,
        )
    )
    return (
        np.stack([points[a:b].sum(0) for a, b in ((0, len(p)), (32, 40), (48, 56))])
        .round(9)
        .tolist()
    )


def evaluate(data, key):
    joint, flat, ix = data
    states, loc, _ = key
    observed = ix == loc
    before = joint.sum((2, 3))
    after = (joint * check(ix, observed)[:, None]).sum((2, 3))
    modes = {
        "fixed": np.zeros(len(ix)),
        "reset": np.full(len(ix), 0.5),
        "full": forecast(after, RATE),
        "record": forecast(before, RATE),
        "pool": forecast(after, 0.0),
        "oracle": states.astype(float),
    }
    out = {k: scores(*mix(joint, a), ix, observed, key) for k, a in modes.items()}
    out["flat"] = scores(flat, modes["reset"], ix, observed, key)
    return out


def study(seeds=SEEDS):
    def trial(rng):
        return [evaluate(*prepare(rng, e)) for e in range(4)]

    return [trial(np.random.default_rng(t)) for t in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
