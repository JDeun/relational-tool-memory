"""Transfer a common expected general-error limit to two successor paths."""

import json

import numpy as np
import rtm_repair_memodaydory_ebonyheathtern as s
from rtm_repair_memodaydory_ebonyheathtern import a, b, c, e, g, t

SEEDS = range(171701001, 171701005)
GRID = [1 + x / 200 for x in range(51)] + [1.5, 2, 4, 8, 16, None]


def adjust(v, u, pub, index):
    score = b.d.norm(v)
    level = GRID[index]
    if level is None:
        return (np.arange(v.shape[1]) == pub[:, None]).astype(float)
    score[np.arange(len(u)), pub] += (level - 1) * (1 - u)
    return b.d.norm(score)


def inputs(seed, k, n, trained):
    coef, model = trained
    w, u, _active, act, y, x = s.observe(s.job(seed, k, n), model[0])
    j = np.minimum(act, 2)
    parts = e.channels(x, model, 1)
    r, ref, err = c.validate(parts, w, j, y, coef)
    rows = c.controls(w, j, y, coef)
    raw = {key: c.mix(parts, rows[key]) for key in ("none", "recent", "independent")}
    raw.update(joint=c.mix(parts, r), direct=ref)
    return raw, u, g.general(x.x), x, act, err


def risk(samples, key, index):
    total = 0.0
    for raw, u, pub in samples:
        out = b.d.vote(adjust(raw[key], u, pub, index))
        total += float(((1 - u) * (out != pub)).sum())
    return total


def calibrate(seed, trained, n=1024):
    samples = [inputs(seed + 3000 + 100 * k, k, n, trained)[:3] for k in range(8)]
    limit = 0.98 * risk(samples, "independent", 0)
    levels = []
    for key in ("joint", "independent"):
        for index in range(len(GRID)):
            cost = risk(samples, key, index)
            if cost <= limit:
                levels.extend([index, cost])
                break
    return [limit, *levels]


def trial(seed, k, trained, param, n=2048):
    raw, u, pub, x, act, err = inputs(seed, k, n, trained)

    def choose(key, ix):
        return t.vote(adjust(raw[key], u, pub, ix))

    joint = t.vote(raw["joint"])
    ind = t.vote(raw["independent"])
    pred = {
        "memory": choose("joint", param[1]),
        "direct": choose("direct", param[1]),
        "independent": choose("independent", param[3]),
        "plain": ind,
        "dynamic": joint,
        "strict": s.decide(pub, ind, joint),
        "recent": t.vote(raw["recent"]),
        "none": t.vote(raw["none"]),
    }
    return c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(act),
            "shift": [
                int((pred["memory"] != joint).sum()),
                int((pred["independent"] != ind).sum()),
            ],
        },
    )


def batch(seed):
    trained = c.fit(seed)
    param = calibrate(seed, trained)
    return [param, [trial(seed + 100 * k, k, trained, param) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
