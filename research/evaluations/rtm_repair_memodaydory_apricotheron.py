"""Choose a single delivered-or-missing recheck across four competing causes."""

import json

import numpy as np
import rtm_repair_memodaydory_oysterplover as o

h, m = o.h, o.m
SEEDS = range(75901001, 75901009)


def proposal(w, param):
    act = h.base.schedule(len(w.task), "cycle")
    x = m.evidence(h.record(w, act, 7))[:, :7]
    cur = o.forward(x, param, 4, 0.1)[0]
    p = cur.sum(2)[:, None, None, :]
    delta = (cur @ o.a.SIGN).transpose(0, 2, 1)[:, :, None, :] * o.effects(param[2])[0][
        :, 1:
    ].T
    gains = sum((p + s * delta).max(-1) for s in (1, -1)) * 0.5
    return gains.reshape(len(x), 8).round(12).argmax(1)


def actions(choice):
    n = len(choice)
    op = h.base.schedule(n, "cycle").copy()
    op[:, -1] = 3
    op[np.arange(n), -1, choice // 2] = 1 + choice % 2
    return op


def history(w, choice):
    x = m.evidence(h.record(w, actions(choice)))
    prev = x.copy()
    prev[:, -1] = 0
    assert (np.abs(x[:, -1]).sum((1, 2)) <= 1).all()
    return prev, x


def prior(x, param, task):
    return o.read(o.forward(x, param, 4, 0.1)[0], param, task)


def choose(w, param):
    hit = []
    for i in range(8):
        x = history(w, np.full(len(w.task), i))[1]
        hit.append(o.grade(prior(x, param, w.task)[1], w.mech[:, -1])[0])
    return int(np.argmax(hit))


def assess(w, param, index):
    n = len(w.task)
    chosen = proposal(w, param)
    before, after = history(w, chosen)
    masked, fixed = history(w, np.full(n, index))
    assert np.array_equal(before, masked)
    scores = {}
    cause = {}
    for key, x in {"masked": before, "fixed": fixed, "select": after}.items():
        scores[key], prob = prior(x, param, w.task)
        cause[key] = o.grade(prob, w.mech[:, -1])
    return {
        "scores": m.grade(w.task, h.query(w), scores, "fixed"),
        "cause": cause,
        "received": [int(abs(x[:, -1]).sum()) for x in (fixed, after)],
        "selected": np.bincount(chosen, minlength=8).tolist(),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param, _ = o.y.train(rng)
    index = choose(h.draw(rng, 256), param)
    return {
        "index": index,
        "env": [assess(h.draw(rng, 128, i), param, index) for i in range(10)],
    }


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
