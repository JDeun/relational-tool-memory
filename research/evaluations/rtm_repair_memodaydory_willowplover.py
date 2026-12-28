"""Integrate out both possible outcomes of one real probe without inspecting either."""

import json

import numpy as np
import rtm_repair_memodaydory_sealark as f

p, d, m, a, h = f.p, f.d, f.m, f.a, f.h
SEEDS = range(77901001, 77901009)


def moments(s):
    q = s.reshape(len(s), -1, 16)
    mass = q.sum(-1)
    first = q @ a.SIGN
    joint = (q @ (a.SIGN[:, :, None] * a.SIGN[:, None, :]).reshape(16, 16)).reshape(
        *mass.shape, 4, 4
    )
    independent = (first[:, :, :, None] * first[:, :, None, :]) / mass.clip(
        min=1.0e-80
    )[:, :, None, None]
    j = np.arange(4)
    independent[:, :, j, j] = mass[:, :, None]
    return mass, first, joint, independent


def values(s, param):
    mass, u, joint, approx = moments(s)
    emit = f.law(param, 7)[0][..., 1:].reshape(-1, 4, 2)
    cmd = f.law(param, 8)[1].reshape(-1, 4, 3)
    trans = param[1] @ a.SIGN
    tau = trans[0, 0]
    np.testing.assert_allclose(trans, tau * a.SIGN, atol=1.0e-10)
    base = f.read(s @ param[1], param)

    def evaluate(pair):
        cross = tau * np.einsum("nbij,bix,bjy->nixjy", pair, emit, cmd, optimize=True)
        return (
            np.maximum(abs(cross), abs(base[:, None, None]))
            .mean((3, 4))
            .reshape(len(s), 8)
        )

    table = np.repeat((f.MODE[:, None] == np.arange(10)), 3, axis=0) * 1.0
    delta = (u[:, :, :, None] * emit).reshape(len(s), len(emit), 8).transpose(
        0, 2, 1
    ) @ table
    old = (mass @ table)[:, None]
    cause = (np.max(old + delta, 2) + np.max(old - delta, 2)) / 2
    return {"pair": evaluate(joint), "approx": evaluate(approx), "cause": cause}


def choices(s, param):
    return {k: v.round(12).argmax(1) for k, v in values(s, param).items()}


def predict(s, param, w, ids):
    x = d.history(w, ids)[:, -1]
    state = f.assimilate(s, x, f.law(param, 7)[0]) @ param[1]
    return p.take(f.read(state, param), w.task), int(abs(x).sum())


def tune(rng, param):
    batch = [d.draw(rng, 32, key) for key in d.MODES[:8]]
    w = h.World(*(np.concatenate(row) for row in zip(*batch, strict=True)))
    s = f.track(d.prefix(w), param)
    q = h.query(w)
    hit = []
    for j in range(8):
        prior = predict(s, param, w, np.full(256, j))[0]
        hit.append((m.infer(q.side, q.reading, prior) == q.result).all(2).sum())
    return int(np.argmax(hit))


def assess(w, param, idx):
    s = f.track(d.prefix(w), param)
    v = values(s, param)
    ids = {k: z.round(12).argmax(1) for k, z in v.items()}
    ids["fixed"] = np.full(len(s), idx)
    base = f.read(s @ param[1], param)
    scores = {"hide": p.take(base, w.task)}
    diagnostic = {}
    for key, i in ids.items():
        scores[key], n = predict(s, param, w, i)
        expected = (
            0.93
            * 0.9
            * 0.5
            * (v["pair"][np.arange(len(s)), i] - abs(base).mean((1, 2)))
        )
        diagnostic[key] = [
            int((ids["pair"] != i).sum()),
            n,
            round(float(4 * expected.sum()), 8),
        ]
    return {"scores": m.grade(w.task, h.query(w), scores, "fixed"), "stats": diagnostic}


def trial(seed):
    rng = np.random.default_rng(seed)
    param = d.train(rng)
    idx = tune(rng, param)
    return {
        "index": idx,
        "env": [assess(d.draw(rng, 128, k), param, idx) for k in d.MODES],
    }


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
