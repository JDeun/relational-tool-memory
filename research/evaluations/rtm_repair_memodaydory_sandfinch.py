"""Transfer from four prior tool incidents in the same observable device slot."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_rainfinch as r

c, d, w = r.c, r.d, r.w
SEEDS = range(69901001, 69901009)


class Ledger(NamedTuple):
    telemetry: np.ndarray
    action: np.ndarray
    reading: np.ndarray
    mask: np.ndarray
    confirmed: np.ndarray


class Episode(NamedTuple):
    ledger: Ledger
    query: w.g.View


def take(o, ix):
    return type(o)(*(v[ix] for v in o))


def batch(rng, n, mode=None):
    # Sample equal numbers in each observed slot without matching on outcomes.
    size = 25 * n + 160
    while True:
        view, state = w.panel(rng, 3 if mode == 4 else 0, size)
        key = r.slot(view)
        idx = [np.flatnonzero(key == i) for i in range(4)]
        if min(map(len, idx)) >= 5 * n:
            break
        size *= 2
    ids = np.stack([i[: 5 * n].reshape(n, 5) for i in idx], 1).reshape(-1)
    o, z = take(view, ids), take(state, ids)
    k = r.slot(o)
    kinds = np.repeat(rng.integers(4, size=n) if mode is None else np.full(n, mode), 20)
    target = np.repeat(rng.integers(4, size=n), 20)
    flip = (
        (kinds == 1)
        | ((kinds == 2) & (k == target))
        | ((kinds == 4) & ((k == 1) | (k == 2)))
    )
    o = r.alter(rng, o, flip, (kinds == 3) & (k == target))
    assert np.array_equal(
        k.reshape(n, 4, 5), np.broadcast_to(np.arange(4)[None, :, None], (n, 4, 5))
    )
    rows = np.arange(20 * n).reshape(-1, 5)
    support = rows[:, :4].ravel()
    i = rows[:, 4]
    prior, hidden = take(o, support), take(z, support)
    a, _, y = w.log(prior, hidden, rng.random(len(support)), 0.1)
    known = rng.random(len(a)) < 0.5
    confirmed = np.where(known[:, None], hidden.change, -1)

    def group(v):
        return v.reshape(4 * n, 4, *v.shape[1:])

    ledger = Ledger(*(group(v) for v in (prior.events, a, y, known, confirmed)))
    return Episode(ledger, take(o, i)), take(z, i)


def encode(log):
    s = log.telemetry[:, :, :, 2] * 2.0 - 1
    timing = log.telemetry[:, :, :, :2].reshape(*s.shape[:2], 4)
    val = np.where(log.mask[:, :, None], log.confirmed * 2.0 - 1, 0.0)
    hit = log.reading[:, :, None] * 2.0 - 1
    allobs = np.concatenate((hit, val), 2)
    cross = (s[:, :, :, None] * allobs[:, :, None, :]).reshape(*s.shape[:2], 6)
    return np.concatenate(
        (
            s,
            timing,
            log.action[:, :, None] * 2.0 - 1,
            allobs,
            log.mask[:, :, None],
            cross,
            np.ones_like(hit),
        ),
        2,
    )


def inputs(m, b):
    o = b.query
    x = d.design(o)
    prior = c.norm(x @ m[0][0])
    return encode(b.ledger), np.column_stack([x, prior]), o.events[:, :, 2] * 2.0 - 1


def designs(data):
    hist, x, s = data
    mean = hist.mean(1)

    def cross(v):
        return np.column_stack((x, v, v * s[:, 0:1], v * s[:, 1:2]))

    return {
        "query": x,
        "pool": np.column_stack([x, mean]),
        "cross": cross(mean),
        "last": cross(hist[:, -1]),
    }


def fit(data, y):
    return {k: c.ridge(v, np.eye(4)[y], 32) for k, v in designs(data).items()}


def predict(m, b, coeff):
    data = inputs(m, b)
    v = designs(data)
    probs = {k: c.norm(v[k] @ u) for k, u in coeff.items()}
    probs.update(old=data[1][:, -4:], hide=c.norm(r.r.hide(b.query) @ m[0][0]))
    return probs


def evaluate(m, b, z, priors):
    o = b.query
    plans, l = r.plan(m, o, priors)
    return {
        name: r.grade(o, z, r.execute(o, z, plans, l, choice))
        for name, choice in [("own", None), ("fixed", plans["old"][0])]
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m = r.train(rng)
    train, y = batch(rng, 1024)
    coeff = fit(inputs(m, train), y.change @ r.KEY)
    out = []
    for i in range(5):
        b, z = batch(rng, 128, i)
        out.append(evaluate(m, b, z, predict(m, b, coeff)))
    return out


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
