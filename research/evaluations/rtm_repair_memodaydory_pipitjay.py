"""Estimate when recent observations warrant shrinking toward a new operating regime."""

import json

import numpy as np
import rtm_repair_memodaydory_apricotheron as b

o, h, m = b.o, b.h, b.m
SEEDS = range(76501001, 76501009)


def design(x, post, recent):
    early = x[:, :4].sum(1)
    late = x[:, 4:].sum(1)
    age = np.max((x != 0) * np.arange(1, 9)[None, :, None, None], 1)
    own = np.concatenate(
        (early * late, abs(early), abs(late), age / 8, abs(x[:, -1])), axis=2
    )
    shock = np.abs(post - recent).sum(1)
    device = np.column_stack(
        (np.ones(len(x)), post.max(1), recent.max(1), shock, own.mean(1))
    )
    shared = np.repeat(device, 4, axis=0)
    centered = own - own.mean(1, keepdims=True)
    return {
        "const": shared[:, :1],
        "device": shared,
        "local": np.column_stack((shared, centered.reshape(len(shared), -1))),
    }


def data(w, param):
    x = b.history(w, b.proposal(w, param))[1]
    scores, probs, _ = o.compare(x, param, w.task)
    tail, belief = o.read(o.forward(x[:, -2:], param, 3, 0)[0], param, w.task)
    raw = scores["k3r0"]
    return design(x, probs["k3r0"], belief), raw, tail - raw, scores


def fit(rng, param):
    worlds = [h.draw(rng, 256, i) for i in (3, 5, 6, 7)]
    world = h.World(*(np.concatenate(v) for v in zip(*worlds, strict=True)))
    feats, base, diff, _ = data(world, param)
    y = (m.relation(h.query(world)) - base).ravel()
    models = {}
    for k, x in feats.items():
        z = x * diff.reshape(-1, 1)
        penalty = 8 * np.eye(z.shape[1])
        penalty[0, 0] = 0
        models[k] = np.linalg.solve(z.T @ z + penalty, z.T @ y)
    return models


def predict(w, param, models):
    feats, base, diff, scores = data(w, param)
    weights = {
        k: (x @ models[k]).clip(0, 1).reshape(base.shape) for k, x in feats.items()
    }
    scores.update({k: base + diff * v for k, v in weights.items()})
    scores["tail"] = base + diff
    return scores, weights


def assess(w, param, models):
    scores, weights = predict(w, param, models)
    selected = w.slot[:, None] == np.arange(4)
    return {
        "scores": m.grade(w.task, h.query(w), scores, "k3r0"),
        "weights": {
            k: [round(float(u.mean()), 9) for u in (v, v[selected], v[~selected])]
            for k, v in weights.items()
        },
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param, _ = o.y.train(rng)
    models = fit(rng, param)
    return {"env": [assess(h.draw(rng, 128, i), param, models) for i in range(10)]}


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
