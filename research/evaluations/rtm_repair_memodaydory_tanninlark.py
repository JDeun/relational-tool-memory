"""Transfer only the requested action timetable and re-run on each destination device."""

import json

import numpy as np
import rtm_repair_memodaydory_shelltern as g

a, c, m = g.a, g.c, g.m
SEEDS = range(74301001, 74301017)


def plans(w, param, rate):
    chosen = g.policy(w, param, rate, "cause")
    out = {
        "own": chosen,
        "other": np.roll(chosen, 1, 0),
        "neighbor": np.roll(chosen, 1, 2),
    }
    for k in range(3):
        assert np.array_equal((chosen == k).sum(0), (out["other"] == k).sum(0))
        assert np.array_equal((chosen == k).sum(2), (out["neighbor"] == k).sum(2))
    for k in ("cycle", "pair"):
        out[k] = g.policy(w, param, rate, k)
    return out


def assess(w, param, rate):
    schedule = plans(w, param, rate)
    priors = {}
    post = {}
    for k, op in schedule.items():
        hist = m.evidence(c.record(w, op))
        priors[k], post[k] = a.read(param, a.forward(param, hist)[0], w.task)
    return {
        "scores": m.grade(w.task, c.query(w), priors, "other"),
        "cause": a.identify(post, w.direction),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param, rate = g.train(rng)
    return {
        "env": [assess(c.draw(rng, 128, i), param, rate) for i in range(len(c.TEST))]
    }


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
