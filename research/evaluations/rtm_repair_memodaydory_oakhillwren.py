"""Transfer an old reset prior only as far as independent predictive evidence supports."""

import json

import numpy as np
import rtm_repair_memodaydory_mistfordfinch as b
from rtm_repair_memodaydory_mistfordfinch import a, r

SEEDS = range(162501001, 162501005)


def rates(x):
    return np.outer([1 - x, x], [1 - x, x])


def stream(seed, k, size):
    rng = np.random.default_rng(seed + 30000)
    old, current = [
        (r.POS, r.POS),
        (r.POS, r.NEG),
        (rates(0.2), rates(0.8)),
        (r.POS, r.POS),
    ][k % 4]
    D = r.laws(r.truth(), size)
    _, history = r.sample(rng, 8192, old, D)
    if k % 4 == 3:
        t = b.Episode(rng, 512, size, current, True)
        order = t.schema.walk()
        x = b.coordinates(order.argsort(1), t.x)
        recent = ((x.right - x.left) % size).reshape(-1, 2)
    else:
        _, recent = r.sample(rng, 512, current, D)
    return current, history, recent


def update(D, history, recent):
    old = r.estimate(D, history)["memory"]
    new = r.estimate(D, recent)["memory"]
    half = r.estimate(D, recent[:256])["memory"]
    pool = r.estimate(D, np.vstack([history, recent]))["memory"]
    j, l = recent[256:].T

    def loglike(m):
        return np.log((D @ m @ D.T)[j, l]).sum()

    z = loglike(half) - loglike(old)
    w = float(np.exp(-np.logaddexp(0.0, -z)))
    return {
        "memory": (1 - w) * old + w * new,
        "old": old,
        "recent": new,
        "average": (old + new) / 2,
        "pool": pool,
        "flat": r.FLAT,
    }, w


def trial(seed, k, model, n=2048):
    size = 8 if k < 4 else 12
    current, history, recent = stream(seed, k, size)
    priors, w = update(r.laws(model[2].kernel, size), history, recent)
    t = b.Episode(seed, n, size, current, k % 4 == 3)
    t.observe()
    v, p, _, u = b.features(t, model)
    rows = b.channels(t.x, t.inv, model[2].kernel, v, p, u)
    pred = {key: b.answer(b.direct(rows, m)) for key, m in priors.items()}
    mix = (1 - w) * b.direct(rows, priors["old"]) + w * b.direct(rows, priors["recent"])
    err = float(abs(mix - b.direct(rows, priors["memory"])).max())
    assert err < 2.0e-12
    return t.evaluate(
        pred,
        error=err,
        changed=int((pred["memory"] != pred["old"]).sum()),
        conflict=int((pred["memory"] != pred["recent"]).sum()),
        params=w,
    )


def batch(seed):
    model = b.fit(seed)
    return [0, [trial(seed + 100 * k, k, model) for k in a.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
