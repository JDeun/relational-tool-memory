"""Collapse the seven possible relationship signatures and tabulate a frozen reader."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_mistyfirwren as v
from rtm_repair_memodaydory_mistyfirwren import a, b, d, f, j, rank, u

SEEDS = range(280301001, 280301009)


def group(known):
    x, p = d.e.atoms(known)
    tags = np.column_stack([p, x[:, -2]])
    _, ids, inverse = np.unique(tags, axis=0, return_index=True, return_inverse=True)
    assert len(ids) == 14
    assert np.array_equal(x[ids][inverse], x) and np.array_equal(p[ids][inverse], p)
    return x[ids], p[ids], inverse.reshape(-1)


def catalog(weights):
    bank = {}
    for key in product((-1, 1), (-1, 1), (-1, 1), (0, 1)):
        x, p, _ = group((np.array([1, *key], float), np.arange(4), None))
        bank[key] = v.neural(x, p, weights[0], False)
    assert sum(y.shape[0] for y in bank.values()) == 224
    return bank


def compressed(post, pack, weights, model, bank=None):
    _, known, tabs = pack
    w = v.alpha(post, known[0], model)
    base = post.ravel() @ tabs
    acc = (1 - w) * base
    if v.confident(acc, w):
        return rank(acc), 0
    x, p, labels = group(known)
    q = np.bincount(labels, weights=post.ravel(), minlength=14)
    order = np.argsort(-q.round(13), kind="stable")
    dest = np.argsort(known[2])
    vals = np.empty((14, 4))
    for step in range(2, 15, 2):
        at = order[step - 2 : step]
        raw = (
            v.neural(x[at], p[at], weights[0], False)
            if bank is None
            else bank[tuple(known[0][1:])][at]
        )
        vals[at] = raw[:, dest]
        acc += w * (q[at] @ vals[at])
        if step < 14 and v.confident(acc, w * q[order[step:]].sum()):
            return rank(acc), step
    return rank(d.mix(w, base, q @ vals)), 14


def lookup(post, pack, bank, model):
    _, known, tabs = pack
    _x, _p, labels = group(known)
    q = np.bincount(labels, weights=post.ravel(), minlength=14)
    raw = bank[tuple(known[0][1:])]
    y = raw[:, np.argsort(known[2])]
    return d.mix(v.alpha(post, known[0], model), post.ravel() @ tabs, q @ y)


def predict(post, pack, weights, model, bank):
    pred, rows = compressed(post, pack, weights, model)
    cached, hits = compressed(post, pack, weights, model, bank)
    full = lookup(post, pack, bank, model)
    before, base, calls = v.partial(post, pack, weights, model)
    assert pred == cached == rank(full) == before and hits == rows
    return pred, [
        rows,
        rows // 2,
        hits,
        base,
        calls,
        14,
        20,
        int(rows == 0),
        int(rows == 14),
    ]


def batch(seed, idx, weights, model, bank):
    params = j.h.fit(seed)

    def read(post, pack, w, m):
        return predict(post, pack, w, m, bank)

    return [
        v.trial(
            seed,
            k,
            u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            params,
            weights,
            model,
            read,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = catalog(weights)
    reports = [batch(s, i, weights, model, bank) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [len(bank) * 14, sum(y.nbytes for y in bank.values())],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
