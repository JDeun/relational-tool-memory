"""A two-neuron conditional layer with symbol permutation symmetry off ties."""

import json

import numpy as np
import rtm_repair_memodaydory_swiftbrookteal as d
from rtm_repair_memodaydory_swiftbrookteal import c, q, s

SEEDS = range(159401001, 159401005)
EXACT = 675 / 1181


def fit_gain(model, seed, n=8192):
    world = q.World(seed + 20000, n, 0)
    x = world.x
    r = q.margin(model, world.record(), x)
    test = x.left != x.right
    y = (x.left == world.answer).astype(float) - (x.right == world.answer)
    total = r[test] @ r[test]
    assert total > 0 and world.calls == n * 16
    return float(np.clip(r[test] @ y[test] / total, 0.0, 1.0))


def margin(x, r, u, gain):
    return (1 - u) * (1.0 - 2.0 * x.mode) + gain * (u * r)


def layer(x, r, u, gain):
    a = margin(x, r, u, gain)
    z = np.maximum(0.0, np.column_stack([a, -a]))
    h = z[:, :1] * s.O[x.left] + z[:, 1:] * s.O[x.right]
    return np.where(a[:, None] == 0, s.O[np.minimum(x.left, x.right)], h)


def direct(x, r, u, gain):
    a = margin(x, r, u, gain)
    return np.where(
        a == 0, np.minimum(x.left, x.right), np.where(a > 0, x.left, x.right)
    )


def trial(seed, k, trained, gain, n=2048):
    model, base, ops, cal = trained
    job = c.Job(seed, n, k)
    x = job.x
    r = q.margin(model, job.w.record(), x)
    w, terms = d.query(job, r, cal)
    u = w[:, 1]
    pred = {a: s.forward(base, *d.features(x, r, u), V, a)[0] for a, V in ops.items()}
    pred["deep"] = pred.pop("memory")
    pred["memory"] = layer(x, r, u, gain)
    pred["direct"] = s.O[direct(x, r, u, gain)]
    pred["rule"] = c.blend(terms, w)
    pred["invert"] = layer(x, -r, u, gain)
    pred["remove"] = layer(x, 0 * r, u, gain)
    a = margin(x, r, u, EXACT)
    expected = pred["rule"]
    i = np.arange(len(u))
    err = abs(expected[i, x.left] - expected[i, x.right] - a) * (x.left != x.right)
    assert err.max() < 2.0e-12
    mask = abs(a) > 1.0e-12
    np.testing.assert_array_equal(
        direct(x, r, u, EXACT)[mask], expected.argmax(1)[mask]
    )
    np.testing.assert_array_equal(pred["memory"].argmax(1), pred["direct"].argmax(1))
    for key in ("memory", "invert", "remove"):
        np.testing.assert_array_equal(pred[key][u == 0].argmax(1), job.general[u == 0])
    assert job.calls == n and job.w.calls == 16 * n
    return dict(
        **job.evaluate(pred),
        error=float(err.max()),
        tied=int(((abs(a) <= 1.0e-12) & (x.left != x.right)).sum()),
    )


def batch(seed):
    trained = d.fit(seed)
    gain = fit_gain(trained[0], seed)
    return [gain, [trial(seed + 100 * k, k, trained, gain) for k in c.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
