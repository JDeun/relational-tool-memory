"""Only five possible successors need mass, regardless of the vocabulary."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_ebonyheathtern as s
from rtm_repair_memodaydory_ebonyheathtern import a, b, c, e, t

SEEDS = range(173101001, 173101005)
SIZES = (8, 16, 24, 32)
DELTA = np.arange(-2, 3)


class View(NamedTuple):
    labels: np.ndarray
    gap: np.ndarray
    public: np.ndarray
    p: np.ndarray
    u: np.ndarray


def job(seed, k, n, sizes=SIZES):
    return e.Cycle(seed, k, n, step=1, size=sizes[k // 2])


def gap(x, n):
    return (x.right - x.left + 2) % n - 2


def view(x, model, u=None):
    kind, base, _ = model
    if u is None:
        u = e.types(x, kind)
    log = b.align(x.inv, x.log)
    old = b.coordinates(x.inv, x.x)
    agree, distinct, follow = b.q.flags(log)
    obs = b.e.kernel(base, 5).sum(2)[gap(log, x.size)]
    ll = np.log(obs[:, :, 0] / obs[:, :, 1])
    extra = np.where(
        follow, np.log(base.high / base.low), np.log((1 - base.high) / (1 - base.low))
    )
    ll += np.where(distinct & agree, (1.0 - 2.0 * log.side) * extra, 0.0)
    p = b.d.prob(base, old, b.d.stats(log, ll))
    delta = gap(old, x.size)
    assert x.size >= 5 and np.all(abs(delta) <= 2)
    labels = np.take_along_axis(x.order, (old.left[:, None] + DELTA) % x.size, axis=1)
    pub = np.where(old.mode, delta, 0) + 2
    return View(labels, delta, pub, p, u)


def branch(v, op, sign):
    codes = b.e.kernel(op, 5)[(sign * v.gap) % 5]
    key = (sign * DELTA - 1) % 5
    raw = v.p[:, None] * codes[:, 0, key] + (1 - v.p[:, None]) * codes[:, 1, key]
    mass = v.u[:, None] * raw
    mass[np.arange(len(v.u)), v.public] += (1 - v.u) * raw.sum(1)
    return mass


def channels(v, op):
    return np.stack([branch(v, op, sign) for sign in (1, -1)])


def vote(labels, m):
    p = b.d.norm(m)
    left, right = p[::2], p[1::2]
    r = right.max(1, keepdims=True)
    limit = left.max(1, keepdims=True) * r - b.d.TOL
    assert np.all(limit > 0)

    def first(names, valid):
        return np.where(valid, names, np.iinfo(names.dtype).max).argmin(1)

    a = first(labels[::2], left * r >= limit)
    row = np.arange(len(a))
    b0 = first(labels[1::2], left[row, a, None] * right >= limit)
    return np.column_stack([labels[::2][row, a], labels[1::2][row, b0]]).ravel()


def trial(seed, k, trained, n=2048):
    coef, model = trained
    w, u, _, act, y, x = s.observe(job(seed, k, n), model[0])
    j = np.minimum(act, 2)
    full = e.channels(x, model, 1)
    r, ref, err = c.validate(full, w, j, y, coef)
    v = view(x, model, u)
    parts = channels(v, model[2])
    pick = np.take_along_axis(full, v.labels[None, :, :], axis=2)
    err = max(
        err,
        float(abs(pick - parts).max()),
        float(abs(full.sum(2) - parts.sum(2)).max()),
    )
    pred = {
        key: vote(v.labels, c.mix(parts, val))
        for key, val in c.controls(w, j, y, coef).items()
    }
    pred["memory"] = vote(v.labels, c.mix(parts, r))
    pred["direct"] = t.vote(ref)
    pred["sparse"] = vote(v.labels, c.mix(parts, c.expand(w, j, y, coef)))
    pred["output"] = vote(v.labels, c.mix(b.d.norm(parts), r))
    assert np.array_equal(pred["memory"], pred["sparse"])
    return c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(act),
            "cells": [int(full.size), int(parts.size), int(x.size * x.size * n)],
        },
    )


def batch(seed):
    trained = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
