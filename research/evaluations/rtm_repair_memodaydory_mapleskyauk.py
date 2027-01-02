"""Separate historical intervention from untouched transfer trials."""

import json

import numpy as np
import rtm_repair_memodaydory_mistfordfinch as b
import rtm_repair_memodaydory_stonebranchjay as h
import rtm_repair_memodaydory_winterbrookfinch as m
from rtm_repair_memodaydory_mistfordfinch import a, d, g, i

SEEDS = range(164301001, 164301005)


def mode(models, service):
    return tuple(
        (l, 0.0 if service else c, 0.0 if service == 2 else e) for l, c, e in models
    )


def episode(rng, n, size, rho):
    return b.Episode(rng, n, size, np.outer([1 - rho, rho], [1 - rho, rho]))


def query(t, rng, state, rho, models):
    size = t.size
    z = t._renamed
    pos = i.gather(t.inv, (z == 0).argmax(1))
    actual = i.gather(z, i.gather(t.order, (pos + 1) % size))
    shape = state.shape
    stale = np.where(
        rng.random(shape) < rho, rng.integers(1, size, shape), t.order[:, 1]
    )
    l, c, e = m.channel(state, models)
    observed = np.where(rng.random(shape) < l, actual, stale)
    clean = np.where(rng.random(shape) < e, rng.integers(1, size, shape), observed)
    return np.where(rng.random(shape) < c, t.order[:, 1], clean)


def history(rng, n, h=0.0, models=m.MODELS, L=16, flip=False):
    states = m.switched(rng, 2 * n, h, L, flip)
    log = m.Archive(rng, states[:-1], 6, models)
    return log, states[-1]


def components(t, model, tab, q, features):
    v, p, _pc, u = features
    old, new = b.channels(t.x, t.inv, model[2].kernel, v, p, u).transpose(1, 0, 2)
    val = tab[q, t.x.left, t.x.right]
    raw = val[:, 0] * p[:, None] + val[:, 1] * (1 - p[:, None])
    gen = np.arange(t.size) == g.general(t.x)[:, None]
    known = u[:, None] * raw + (1 - u[:, None]) * raw.sum(1, keepdims=True) * gen
    return old, new, known


def weights(n, same, rho, lce):
    l, c, e = lce
    u = 1 / (n - 1)
    x = (1 - c) * (1 - e)
    y = x * l
    shared = c * same + (1 - c) * e * u + (x - y) * ((1 - rho) * same + rho * u)
    return np.column_stack(
        [
            (1 - rho) * (shared + y * same),
            rho * shared + 0.0 * same,
            np.full_like(same, rho * y * u, dtype=float),
        ]
    )


def hidden(n, same, rho, models, rate):
    w0, w1 = (weights(n, same, rho, x) for x in models)
    return np.maximum(0, w0 + (w1 - w0) * rate[:, None])


def combine(w, parts):
    return sum(x * v[:, None] for x, v in zip(parts, w.T))


def expanded(n, same, rho, parts, lce):
    old, new, known = parts
    l, c, e = lce
    u = 1 / (n - 1)
    c0 = same[:, None].astype(float)
    base = (1 - rho) * old + rho * new
    copied = c0 * base
    expired = ((1 - rho) * c0 + rho * u) * base
    fresh = c0 * (1 - rho) * old + rho * u * known
    return c * copied + (1 - c) * (
        e * u * base + (1 - e) * ((1 - l) * expired + l * fresh)
    )


def vote(y):
    return b.answer(y[::2, :, None] * y[1::2, None, :])


def tables(model, sizes=(6, 8)):
    return {n: h.triples(model[2].kernel, n)[0] for n in sizes}


def score(t, model, tab, q, rho, models, rates, truth, baseline=True):
    same = q == t.order[:, 1]
    parts = components(t, model, tab, q, b.features(t, model))
    f0, f1 = [expanded(t.size, same, rho, parts, x) for x in models]
    rate = rates["memory"]
    y = combine(hidden(t.size, same, rho, models, rate), parts)
    ref = f0 * (1 - rate[:, None]) + f1 * rate[:, None]
    err = float(abs(d.norm(y) - d.norm(ref)).max())
    assert err < 2e-12
    pred = {"memory": vote(y), "direct": vote(ref)}
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    for name, w in dict(**rates, flat=np.full_like(rate, 0.5), oracle=truth).items():
        if name != "memory":
            pred[name] = vote(f0 * (1 - w[:, None]) + f1 * w[:, None])
    if baseline:
        pred["skip"] = vote((1 - rho) * parts[0] + rho * parts[1])
        pred["output"] = vote(
            d.norm(f0) * (1 - rate[:, None]) + d.norm(f1) * rate[:, None]
        )
        pred["hard"] = vote(np.where(rate[:, None] > 0.5, f1, f0))
        pred["reverse"] = vote(f0 * rate[:, None] + f1 * (1 - rate[:, None]))
    return t.evaluate(
        pred,
        error=err,
        tied=int((abs(rate - 0.5) < 1e-12).sum()),
        conflict=int((pred["memory"] != pred["oracle"]).sum()),
        changed=int((pred["memory"] != pred["flat"]).sum()),
    )


def trial(seed, k, model, tabs, n=2048):
    size = (6, 8)[k % 2]
    rho = (0.5, 0.1, 0.9, 0.5)[k // 2]
    models = mode(m.MODELS, int(k >= 6))
    rng = np.random.default_rng(seed)
    log, state = history(rng, n)
    rate = m.filter_state(m.odds(log.ask(True)), 0.0)
    t = episode(rng, n, size, rho)
    t.observe()
    q = query(t, rng, state, rho, models)
    result = score(t, model, tabs[size], q, rho, models, {"memory": rate}, state)
    if k < 2:
        assert result["changed"] == 0
    return result


def batch(seed):
    model = b.fit(seed)
    tabs = tables(model)
    return [0, [trial(seed + k * 100, k, model, tabs) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
