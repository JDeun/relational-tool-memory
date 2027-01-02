"""Regress continuation values on disjoint cohorts with a single logged probe."""

import json

import numpy as np
import rtm_repair_memodaydory_coastprion as c

SEEDS = range(65801001, 65801005)
LENGTH = (1, 2, 4, 8)
COST = 0.002


def signals(seq, j):
    q = c.quality(j)
    d = q[:, 0] - q[:, 1]
    return np.column_stack([c.feat(seq), q, d, abs(d), q.max(1), 100 * d * d])


def rewards(j, action, result, key):
    expected = c.quality(j).max(1)
    chosen = c.route(j)
    pred = j[np.arange(len(j)), chosen, result].round(12).argmax(1)
    actual = (pred == key).astype(float)
    return {
        "model": expected,
        "corrected": expected + 2 * (action == chosen) * (actual - expected),
    }


def gates(model, rng, n=1024):
    rules = {"model": {}, "corrected": {}}
    for k in (4, 2, 1):
        o, z = c.pool(rng, n)
        a = rng.integers(2, size=len(o.x))
        y = c.g.probe(o, z, a)
        key = c.resolved(o, z)
        future = {}
        for m in (8, 4, 2, 1):
            if m < k:
                break
            seq = o.events[:, :m]
            joint = c.infer(model, seq)["avg"]
            r = rewards(joint, a, y, key)
            x = signals(seq, joint)
            for name, gate in rules.items():
                stop = r[name] - m * COST
                if m == k:
                    gate[k] = c.ridge(x, future[name] - stop, 128)
                elif m == 8:
                    future[name] = stop
                else:
                    future[name] = np.where(x @ gate[m] > 0, future[name], stop)
    return rules


def read(model, events, gate=None, force=None):
    b = len(events)
    active = np.arange(b)
    used = np.zeros(b, int)
    scratch = np.zeros((b, 8, 3), int)
    result = np.empty((b, 2, 2, 4))
    prev = 0
    for k in LENGTH:
        if not len(active):
            break
        scratch[active, prev:k] = events[active, prev:k]
        seq = scratch[active, :k]
        j = c.infer(model, seq)["avg"]
        if force is not None:
            stop = force[active] == k
        elif k == 8:
            stop = np.ones(len(active), bool)
        else:
            stop = signals(seq, j) @ gate[k] <= 0
        result[active[stop]] = j[stop]
        used[active[stop]] = k
        active = active[~stop]
        prev = k
    assert not len(active)
    return used, result


def evaluate(model, rules, rng, e, b=256):
    o, z = c.g.panel(rng, e, b)
    results = {}

    def measure(name, decision):
        k, j = decision
        a, _, p = c.act(o, z, j)
        results[name] = (k, p, j.sum(2).mean(1), a)

    for d in LENGTH:
        measure(str(d), read(model, o.events, force=np.full(b, d)))
    for key, gate in rules.items():
        k, j = read(model, o.events, gate)
        measure(key, (k, j))
        measure(key + "_rotate", read(model, o.events, force=np.roll(k, 1)))
    truth = c.resolved(o, z)
    out = {}
    for name, (k, p, ref, a) in results.items():
        s = c.scores(p, ref, a, truth)
        out[name] = s + [int(k.sum())] + [int((k == i).sum()) for i in LENGTH]
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    model = c.fit(rng)
    gate = gates(model, rng)
    return [evaluate(model, gate, rng, e) for e in range(4)]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
