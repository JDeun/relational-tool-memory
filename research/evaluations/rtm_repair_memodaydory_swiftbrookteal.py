"""Condition a learned first-layer transformation on a noisy task posterior."""

import json

import numpy as np
import rtm_repair_memodaydory_silverharrierjay as c
from rtm_repair_memodaydory_silverharrierjay import q, s

SEEDS = range(159001001, 159001005)


def query(job, r, cal):
    terms = np.stack([s.O[job.general], c.tool(job.x, r)], 1)
    w = c.prior(cal, job.flag, job.known)
    side = c.plan(terms, w, cal, job.coin)[0]
    return c.update(cal, w, side, job.ask(side)), terms


def features(x, r, u):
    h, d = s.inputs(x)
    h[:, 9] = 1 - u
    f = np.hstack([(u * r)[:, None] * d, (u * (1 - u))[:, None] * d])
    return h, f, np.ones_like(r)


def fit(seed, arms=s.NAMES, n=8192):
    cal = c.calibrate(seed)
    if arms == ("rule",):
        return q.fit(seed), [], {}, cal
    model, base, V = s.train(seed, arms)
    job = c.Job(seed + 4000, n, 1)
    r = q.margin(model, job.w.record(), job.x)
    w, _ = query(job, r, cal)
    h, f, one = features(job.x, r, w[:, 1])
    target = np.where(job._t, job.w.answer, job.general)
    rows = np.tile(np.arange(2 * n), 3).reshape(-1, 256)
    assert job.w.calls == 16 * n and job.calls == n

    def learn(key):
        J = np.zeros_like(V[key])

        def grad(i):
            p, cache = s.forward(base, h[i], f[i], one[i], np.vstack([V[key], J]), key)
            return [
                s.backward(base, h[i], f[i], one[i], p, target[i], cache, key)[0][4:]
            ]

        s.optimize([J], rows, grad, 0.02)
        return np.vstack([V[key], J])

    return model, base, {a: learn(a) for a in arms}, cal


def explicit(base, x, r, u, V):
    h, _ = s.inputs(x)
    h[:, 9] = 1 - u
    A, J = np.split(V, 2)
    z = (
        h @ base[0]
        + (u * r)[:, None] * (A[x.left] - A[x.right])
        + (u * (1 - u))[:, None] * (J[x.left] - J[x.right])
    )
    return s.softmax(np.maximum(0, np.maximum(0, z) @ base[1]) @ base[2])


def trial(seed, k, trained, n=2048):
    model, base, ops, cal = trained
    j = c.Job(seed, n, k)
    x = j.x
    r = q.margin(model, j.w.record(), x)
    w, terms = query(j, r, cal)
    u = w[:, 1]
    V = ops["memory"]

    def run(v=u, b=r, M=V, key="memory"):
        return s.forward(base, *features(x, b, v), M, key)

    pred = {a: run(M=ops[a], key=a)[0] for a in ops}
    pred["rule"] = c.blend(terms, w)
    pred["direct"] = explicit(base, x, r, u, V)
    err = float(abs(pred["direct"] - pred["memory"]).max())
    assert err < 2.0e-12
    np.testing.assert_array_equal(pred["direct"].argmax(1), pred["memory"].argmax(1))
    pred["plain"] = run(M=np.vstack([V[:4], np.zeros_like(V[:4])]))[0]
    pred["remove"], cache = run(b=0 * r)
    pred["invert"] = run(b=-r)[0]
    pred["hard"] = run(v=w.argmax(1).astype(float))[0]
    gen = run(v=0 * u)[0]
    tool = run(v=0 * u + 1)[0]
    pred["mix"] = c.blend(np.stack([gen, tool], 1), w)
    ref = s.forward(base, *s.inputs(x, True), 0 * r, V[:4], "base")[0]
    np.testing.assert_array_equal(ref, gen)
    np.testing.assert_array_equal(ref, run(v=0 * u, b=-r)[0])
    if j.known:
        mask = u == 0
        np.testing.assert_array_equal(ref[mask], pred["memory"][mask])
        np.testing.assert_array_equal(tool[~mask], pred["memory"][~mask])
    changed = ((cache[0] > 0) != (run()[1][0] > 0)).any(1)
    assert j.calls == n and j.w.calls == 16 * n
    return dict(**j.evaluate(pred), error=err, changed=int(changed.sum()))


def batch(seed):
    trained = fit(seed)
    return [trained[0], [trial(seed + 100 * k, k, trained) for k in c.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
