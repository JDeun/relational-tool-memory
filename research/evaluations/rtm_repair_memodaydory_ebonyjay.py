"""A single pending observation admits a compact conditional readout."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_willowplover as g

f, p, d, a, h, m = g.f, g.p, g.d, g.a, g.h, g.m
SEEDS = range(78101001, 78101007)


class Memory(NamedTuple):
    base: np.ndarray
    cross: np.ndarray
    mean: np.ndarray
    kinds: np.ndarray
    mixed: np.ndarray


def build(s, param, ids):
    n = len(s)
    mass, first, joint, approx = g.moments(s)
    emit = f.law(param, 7)[0][..., 1:].reshape(-1, 8).T[ids]
    pol = first[np.arange(n), :, ids // 2] * emit
    weights = np.repeat(f.MODE, 3)[:, None] == np.arange(10)
    mu = pol.sum(1)
    prior = f.read(s @ param[1], param)
    cmd = f.law(param, 8)[1].reshape(-1, 4, 3)
    tau = (param[1] @ a.SIGN)[0, 0]

    def form(pair):
        selected = pair[np.arange(n), :, ids // 2, :]
        cross = tau * np.einsum("nb,nbj,bjc->njc", emit, selected, cmd)
        return Memory(prior, cross, mu, mass @ weights, pol @ weights)

    return form(joint), form(approx)


def revise(row, y):
    den = 1 + y * row.mean
    if np.min(den) <= 0:
        raise ValueError("nonpositive probability")
    pred = (row.base + y[:, None, None] * row.cross) / den[:, None, None]
    post = (row.kinds + y[:, None] * row.mixed) / den[:, None]
    return pred, post


def pack(row):
    signs = np.stack(
        [
            np.sign(row.base + y * row.cross).reshape(len(row.base), 12)
            for y in (-1, 0, 1)
        ],
        1,
    )
    raw = (signs + 1).astype(np.uint8).reshape(-1, 36)
    return np.packbits(np.stack([raw & 1, raw >> 1], -1).reshape(-1, 72), axis=1)


def unpack(code, y):
    raw = np.unpackbits(code, axis=1).reshape(len(code), 3, 4, 3, 2)
    return (raw @ np.array([1, 2]))[np.arange(len(code)), 1 + y.astype(int)] - 1


def record(w, param):
    s = f.track(d.prefix(w), param)
    ids = g.choices(s, param)["pair"]
    x = d.history(w, ids)[:, -1]
    return s, ids, x


def test(w, param):
    s, ids, x = record(w, param)
    y = x.sum((1, 2))
    cur = f.assimilate(s, x, f.law(param, 7)[0]) @ param[1]
    full = f.read(cur, param)
    exact, approx = build(s, param, ids)
    pred, post = revise(exact, y)
    small = revise(approx, y)[0]
    err = [float(abs(pred - full).max()), float(abs(post - f.evidence(cur)).max())]
    packed = pack(exact)
    assert packed.shape == (len(w.task), 9)
    signs = unpack(packed, y)
    assert np.array_equal(signs, np.sign(pred))
    scores = {
        k: p.take(v, w.task)
        for k, v in {
            "full": full,
            "compact": pred,
            "independent": small,
            "prior": exact.base,
            "table": signs,
        }.items()
    }
    return {
        "scores": m.grade(w.task, h.query(w), scores, "full"),
        "error": err,
        "sign": int((signs != np.sign(full)).sum()),
        "width": [s[0].size, sum(t[0].size for t in exact), packed.shape[1]],
        "arrived": int(abs(y).sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param = d.train(rng)
    return [test(d.draw(rng, 128, k), param) for k in d.MODES]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
