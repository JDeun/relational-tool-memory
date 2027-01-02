"""Learn validity from a single past lookup and subsequent unlabeled observations."""

import json

import numpy as np
import rtm_repair_memodaydory_springbaydove as s
from rtm_repair_memodaydory_springbaydove import a, b, h, r

SEEDS = range(163701001, 163701005)


def likelihood(x, y):
    fresh = x.sum((1, 2))
    stale = y.sum((1, 2))
    assert np.min(stale) > 0
    return fresh / stale


def mle(ratio):
    delta = ratio - 1
    if not delta.any():
        return 0.5
    if delta.sum() <= 0:
        return 0.0
    if ratio.min() > 0 and (delta / ratio).sum() >= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(48):
        x = (lo + hi) / 2
        if (delta / (1 + x * delta)).sum() > 0:
            lo = x
        else:
            hi = x
    return (lo + hi) / 2


def past(seed, n, size, model, table, pi, rate, extra):
    rng = np.random.default_rng(seed)
    t = b.Episode(rng, n, size, r.POS)
    t.observe()
    res = s.queries(t, rng, rate, extra)
    if extra:
        res, other = res
    f, z = s.predict(t, model, table, pi, res)
    ratio = likelihood(f, z)
    if not extra:
        return ratio
    chance = s.chance(pi, size)
    return ratio, float(
        np.clip(((res == other).mean() - chance) / (1 - chance), 0.0, 1.0)
    )


def evaluate(seed, n, size, model, table, pi, actual, rates, params, err):
    rng = np.random.default_rng(seed)
    t = b.Episode(rng, n, size, r.POS)
    t.observe()
    res = s.queries(t, rng, actual)
    fresh, stale = s.predict(t, model, table, pi, res)
    impossible = fresh.sum((1, 2)) == 0
    fresh[impossible] = stale[impossible]
    pred = {
        tag: b.answer(w * fresh + (1 - w) * stale)
        for tag, w in dict(**rates, trust=1.0, skip=0.0, flat=0.5, ideal=actual).items()
    }
    if "repeat" in rates:
        w = rates["memory"]
        pred["output"] = b.answer(w * s.normalize(fresh) + (1 - w) * s.normalize(stale))
    return t.evaluate(
        pred,
        error=err,
        params=params,
        tied=int(impossible.sum()),
        conflict=int((pred["memory"] != pred["skip"]).sum()),
        changed=int((pred["memory"] != pred["trust"]).sum()),
    )


def trial(seed, k, model, tables, n=2048):
    size = (6, 8)[k % 2]
    table, err = tables[size]
    actual = (1.0, 0.75, 0.25, 0.0)[k // 2]
    pi = r.fit(seed, size, r.POS, model[2].kernel)["memory"]
    v, rep = past(seed + 40000, 512, size, model, table, pi, actual, True)
    est = mle(v)
    rates = {"memory": est, "repeat": rep}
    return evaluate(seed, n, size, model, table, pi, actual, rates, [est, rep], err)


def batch(seed):
    model = b.fit(seed)
    tables = {n: h.triples(model[2].kernel, n) for n in (6, 8)}
    return [0, [trial(seed + 100 * k, k, model, tables) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
