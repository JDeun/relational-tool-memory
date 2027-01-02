"""Estimate a site-specific trust prior from independent unlabeled service episodes."""

import json

import numpy as np
import rtm_repair_memodaydory_jetpuffin as h
from rtm_repair_memodaydory_jetpuffin import f, o

SEEDS = range(54801001, 54801033)
PRIOR = np.array(
    [
        [0.85, 0.05, 0.05, 0.05],
        [0.05, 0.8, 0.05, 0.1],
        [0.05, 0.05, 0.1, 0.8],
        [0.85, 0.05, 0.05, 0.05],
    ]
)


def learn(scores):
    weights = np.array([h.weights(s, 0.5) for s in scores])
    prior = np.full(4, 0.25)
    for _ in range(16):
        prior = o.normalize(1 + o.normalize(weights * prior).sum(0))
    return prior


def history(rng, p):
    scores = []
    hidden = rng.choice(4, 12, p=p)
    for j in hidden:
        old, now, _ = h.data(rng, 16, j)
        scores.append(h.evidence(old, now))
    return learn(scores), o.normalize(np.bincount(hidden, minlength=4) + 1)


def one(rng, env):
    p = PRIOR[env]
    learned, labels = history(rng, p)
    which = int(rng.choice(4, p=p)) if env != 3 else 3
    old, now, active = h.data(rng, 16, which)
    arms, parts, gates, _ = h.models(old, now)
    weights = {
        "flat": gates["split_soft"],
        "learned": o.normalize(learned * gates["split_soft"]),
        "blend": o.normalize((learned + 0.25) * gates["split_soft"]),
        "past_labels": o.normalize(labels * gates["split_soft"]),
    }
    arms = {key: arms[key] for key in ("whole_soft", "joint", "keep", "split", "pool")}
    arms.update({k: h.mix(parts, v) for k, v in weights.items()})
    true = o.tables([(1.0, *active)])
    results = h.assess(arms, true, f.draw(rng, true))
    brier = {k: float(((q - np.eye(4)[which]) ** 2).sum()) for k, q in weights.items()}
    return {
        "arms": {k: t.round(10).tolist() for k, t in results.items()},
        "brier": brier,
        "prior": learned.tolist(),
        "actual": which,
    }


def study(seeds=SEEDS):
    def trial(seed):
        rng = np.random.default_rng(seed)
        return [one(rng, i) for i in range(4)]

    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
