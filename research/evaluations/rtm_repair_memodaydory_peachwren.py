"""At maintenance, give sign and mechanism revisions distinct latent causes."""

import json

import numpy as np
import rtm_repair_memodaydory_hazelpipit as d

a, h, m = d.a, d.h, d.m
SEEDS = range(77501001, 77501009)
KEYS = ("keep", "flip", "switch", "both", "lose_sign", "lose_cause", "lose_all")


def branches(s, param):
    swap = (s.sum(1, keepdims=True) - s) * 0.5
    reset = s.sum(2, keepdims=True) * param[0]
    uniform = np.repeat(s.mean(1, keepdims=True), 3, 1)
    return np.stack(
        [
            s,
            s[:, :, ::-1],
            swap,
            swap[:, :, ::-1],
            reset,
            uniform,
            uniform.sum(2, keepdims=True) * param[0],
        ],
        1,
    )


def track(x, param):
    state = a.forward(param, x[:, :4])[0]
    cur = branches(state, param)
    mass = np.ones(cur.shape[:2])
    for f in a.likelihood(x[:, 4:], param[2]).transpose(1, 0, 2, 3):
        v = cur * f[:, None]
        z = v.sum((2, 3))
        mass *= z
        cur = (v / z[:, :, None, None]) @ param[1]
    return cur, mass


def combine(state, mass, sel):
    z = mass[:, sel]
    weights = z / z.sum(1, keepdims=True)
    return (state[:, sel] * weights[:, :, None, None]).sum(1), weights


def read(state, param):
    return (state @ a.SIGN).transpose(0, 2, 1) @ (
        param[2][0] * np.array([[1, 1, -1], [1, -1, 1], [1, -1, -1]])
    )


def take(v, task):
    return np.take_along_axis(v, task[:, :, None], axis=2)[:, :, 0]


def compare(x, param):
    state, mass = track(x, param)
    scores = {k: read(state[:, i], param) for i, k in enumerate(KEYS)}
    tied, tw = combine(state, mass, [0, 3])
    free, fw = combine(state, mass, [0, 1, 2, 3])
    scores.update(tied=read(tied, param), free=read(free, param))
    rates = np.stack([tw[:, 1], fw[:, 1] + fw[:, 3], fw[:, 2] + fw[:, 3]], 1)
    return scores, rates


def test(w, param, rng):
    x = d.history(w, rng.integers(8, size=len(w.task)))
    scores, rates = compare(x, param)
    pred = {k: take(z, w.task) for k, z in scores.items()}
    return {
        "scores": m.grade(w.task, h.query(w), pred, "tied"),
        "rates": rates.mean(0).round(9).tolist(),
        "received": int(abs(x).sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param = d.train(rng)
    return [test(d.draw(rng, 128, mode), param, rng) for mode in d.MODES]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
