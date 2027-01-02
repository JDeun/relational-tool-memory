"""Explicit alternatives share one pre-maintenance sign process."""

import json

import numpy as np
import rtm_repair_memodaydory_oysterplover as o
import rtm_repair_memodaydory_peachwren as p

d, a, m, h = p.d, p.a, p.m, p.h
SEEDS = range(77701001, 77701007)


def alternatives():
    branch = []
    for mode in range(10):
        for slot in range(4 if mode in (5, 6, 7) else 1):
            for step in (1, 2) if mode in (2, 3, 4, 5, 7) else (0,):
                branch.append((mode, slot, step))
    return np.array(branch).T


MODE, SLOT, STEP = alternatives()


def weights(count):
    keep = MODE < count
    return keep / (np.bincount(MODE)[MODE] * count)


def law(param, t):
    mode = MODE[:, None, None]
    loc = SLOT[:, None, None] == np.arange(4)
    flip = np.isin(mode, (1, 3, 7)) | ((mode == 6) & loc)
    switch = (
        np.isin(mode, (2, 3)) | ((mode == 4) & (t == 4)) | (np.isin(mode, (5, 7)) & loc)
    )
    k = (np.arange(3)[None, :, None] + STEP[:, None, None] * switch) % 3
    k = np.where(mode == 8, 3, k)
    e, c = o.effects(param[2])
    s = np.where(flip, -1.0, 1.0)[..., None]
    pol = np.where((mode == 9)[..., None] & (np.arange(3) > 0), -1.0, 1.0)
    return e[k] * s * pol, c[k] * s


def assimilate(cur, x, emit):
    v = np.einsum("nic,lkic->nlki", x, emit)
    factor = np.ones_like(cur)
    for i in range(4):
        factor *= 1 + v[..., i, None] * a.SIGN[:, i]
    z = cur * factor
    return z / z.sum((1, 2, 3), keepdims=True)


def track(x, param, count=10):
    s = a.forward(param, x[:, :4])[0]
    cur = s[:, None] * weights(count)[None, :, None, None]
    for i in range(4, x.shape[1]):
        cur = assimilate(cur, x[:, i], law(param, i)[0]) @ param[1]
    return cur


def select(s, count):
    chosen = s * (MODE < count)[None, :, None, None]
    return chosen / chosen.sum((1, 2, 3), keepdims=True)


def read(s, param):
    return np.einsum("nlki,lkic->nic", s @ a.SIGN, law(param, 8)[1])


def evidence(s):
    return s.sum((2, 3)) @ (MODE[:, None] == np.arange(10))


def test(w, param, rng):
    x = d.history(w, rng.integers(8, size=len(w.task)))
    s = track(x, param)
    v = {str(k): read(select(s, k), param) for k in (4, 8, 10)}
    np.testing.assert_allclose(
        v["4"], p.compare(x, param)[0]["free"], rtol=0, atol=1.0e-11
    )
    scores = {k: p.take(z, w.task) for k, z in v.items()}
    return {
        "scores": m.grade(w.task, h.query(w), scores, "4"),
        "post": evidence(s).mean(0).round(9).tolist(),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param = d.train(rng)
    return [test(d.draw(rng, 128, mode), param, rng) for mode in d.MODES]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
