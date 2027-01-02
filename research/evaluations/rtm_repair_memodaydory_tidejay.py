"""Keep the target stream and permute only its three peers within the same environment."""

import json

import numpy as np
import rtm_repair_memodaydory_bushchough as b

a, l, r = b.a, b.l, b.r
SEEDS = range(72701001, 72701013)


def swap(model, data):
    e, h, v = data
    views = []
    for j in range(4):
        y = np.roll(e, -1, axis=0)
        y[:, :, j] = e[:, :, j]
        views.append(y)
    n = len(e)
    combined = np.concatenate(views)

    def readout(z):
        p = z.reshape(4, n, 4, 4)
        return np.stack([p[i, :, i] for i in range(4)], 1).reshape(-1, 4)

    other = b.extra((combined, np.tile(h, (4, 1)), np.tile(v, (4, 1))), model[2])
    return {k: readout(val) for k, val in other.items()}


def assess(model, batch, z):
    m = model[0]
    data = a.data(m, batch)
    base = b.predict(model, data)
    other = swap(model, data)
    assert np.allclose(other["isolated"], base["isolated"], rtol=0, atol=1.0e-12)
    priors = {k: base[k] for k in ("bayes", "old", "isolated", "decay")}
    priors["swapped"] = other["bayes"]
    y = np.eye(4)[z.change @ r.KEY]
    error = {k: float(((v - y) ** 2).sum()) for k, v in priors.items()}
    o = batch.query
    plans, link = r.plan(m, o, priors)
    out = {}
    for key, force in (("own", None), ("fixed", plans["old"][0])):
        obs = r.execute(o, z, plans, link, force)
        out[key] = r.grade(o, z, obs, base="swapped")
    return dict(error=error, **out)


def trial(seed):
    rng = np.random.default_rng(seed)
    model, _, _ = b.train(rng)
    return [assess(model, *l.batch(rng, 128, i)) for i in range(len(l.TEST))]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
