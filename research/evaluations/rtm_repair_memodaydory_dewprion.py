"""Choose the fixed schedules using fresh training devices and no test outcomes."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_shelltern as g

a, c, m = g.a, g.c, g.m
SEEDS = range(74701001, 74701013)
POLICIES = [*product(range(5), repeat=2), "cycle"]


def schedule(n, name):
    i = np.arange(8)[:, None]
    j = (np.arange(4) + i) % 4
    if name == "cycle":
        act = np.array([0, 0, 1, 2])[j]
    else:
        count = np.where(i < 4, name[0], name[1])
        act = np.where(j < count, 0, 1 + (j - count + i) % 2)
    return np.broadcast_to(act, (n, 8, 4))


def collect(w, param, action):
    obs = c.record(w, action)
    state = a.forward(param, m.evidence(obs))[0]
    return a.read(param, state, w.task)


def select(w, param):
    rows = []
    for name in POLICIES:
        pred, post = collect(w, param, schedule(len(w.task), name))
        cause = a.identify({"candidate": post}, w.direction)["candidate"][0]
        q = c.query(w)
        hit = (m.infer(q.side, q.reading, pred) == q.result).all(-1).sum()
        rows.append((cause, hit))
    return np.argmax(rows, axis=0).tolist()


def compare(w, param, arrival, chosen):
    opts = {
        key: schedule(len(w.task), POLICIES[ix])
        for key, ix in zip(("causal_fixed", "pair_fixed"), chosen, strict=True)
    }
    opts["adaptive"] = g.policy(w, param, arrival, "cause")
    scores = {}
    mech = {}
    for key, op in opts.items():
        scores[key], mech[key] = collect(w, param, op)
    return {
        "scores": m.grade(w.task, c.query(w), scores, "pair_fixed"),
        "cause": a.identify(mech, w.direction),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param, arrival = g.train(rng)
    chosen = select(c.draw(rng, 256), param)
    return {
        "chosen": [POLICIES[ix] for ix in chosen],
        "env": [
            compare(c.draw(rng, 128, i), param, arrival, chosen)
            for i in range(len(c.TEST))
        ],
    }


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
