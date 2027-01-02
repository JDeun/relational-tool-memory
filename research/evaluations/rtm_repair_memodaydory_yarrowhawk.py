"""Prospective replication against a selected schedule under delayed actions."""

import json

import numpy as np
import rtm_repair_memodaydory_mossheron as h

a, m, g, base = h.a, h.m, h.g, h.base
SEEDS = range(75101001, 75101017)


def train(rng):
    w = h.draw(rng, 512)
    log = h.record(w)
    force = np.isin(log.action, (1, 2))
    arr = []
    for mask in (log.action == 0, force):
        arr.append((mask & (log.arrived > 0)).sum((0, 2)) / mask.sum((0, 2)))
    return a.fit(m.evidence(log)), np.stack([*arr, arr[1]], 1)


def state(log, param, i):
    if i == 0:
        return np.broadcast_to(param[0] / 3, (len(log.action), 3, 16))
    return a.forward(param, m.evidence(log)[:, :i])[0]


def values(w, action, param, rate, i, goal="cause"):
    observed = h.record(w, action, i)
    current = state(observed, param, i)
    return (g.values(current, param[2], 1.0, goal) * rate[i]).round(12)


def policy(w, param, rate):
    action = np.zeros_like(w.action)
    for i in range(8):
        action[:, i] = values(w, action, param, rate, i).argmax(2)
    return action


def collect(w, param, op):
    log = h.record(w, op)
    prior, post = a.read(param, a.forward(param, m.evidence(log))[0], w.task)
    return (
        prior,
        post,
        np.bincount(op.ravel(), minlength=3).tolist()
        + [int((log.arrived > 0).sum()), int(((op == 0) & (log.arrived > 0)).sum())],
    )


def select(w, param, bank):
    scores = []
    for plan in bank:
        pred = collect(w, param, plan)[0]
        q = h.query(w)
        scores.append(int((m.infer(q.side, q.reading, pred) == q.result).all(-1).sum()))
    return int(np.argmax(scores))


def bank(n):
    return [base.schedule(n, p) for p in base.POLICIES]


def assess(w, param, plans):
    prior = {}
    mech = {}
    cost = {}
    for name, op in plans.items():
        prior[name], mech[name], cost[name] = collect(w, param, op)
    y = h.query(w)
    return {
        "scores": m.grade(w.task, y, prior, "fixed"),
        "cost": cost,
        "cause": a.identify(mech, w.mech[:, -1, 0]),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param, rate = train(rng)
    chosen = select(h.draw(rng, 256), param, bank(256))
    fixed = bank(128)[chosen]
    out = []
    for i in range(len(h.TEST)):
        w = h.draw(rng, 128, i)
        out.append(
            assess(w, param, {"fixed": fixed, "adaptive": policy(w, param, rate)})
        )
    return {"chosen": chosen, "env": out}


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
