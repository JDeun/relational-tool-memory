"""Compare five active policies with one general-risk budget."""

import json

import numpy as np
import rtm_repair_memodaydory_clearpeakchat as j
from rtm_repair_memodaydory_quartzbankrobin import a, c, e, f, g, h, i

SEEDS = range(178501001, 178501005)
POLICIES = {
    "memory": j.policy("memory"),
    "neutral": j.policy("neutral"),
    "simple": j.policy("independent"),
    "version": j.v.selector,
    "random": "random",
}


def event(seed, k, n, trained, rule):
    _, w, act, y, x, parts = j.v.observe(seed, k, n, trained, rule)
    v = f.view(x, trained[1])
    idx = np.minimum(act, 2)
    mass = c.weights(h.channel(w, trained[0], "memory"), idx, y)
    return (v, c.mix(parts, mass)), (w, act, y, x, parts)


def vote(v, raw, z):
    return g.winner(v.labels, i.q.norm(raw, v.u, v.public, z))


def risk(samples, z):
    return sum(
        float(
            (
                (vote(v, raw, z) != v.labels[np.arange(len(v.u)), v.public]) * (1 - v.u)
            ).sum()
        )
        for v, raw in samples
    )


def fit(samples, cap):
    margin = np.concatenate([i.q.cross(m, v.u, v.public) for v, m in samples])
    cost = np.concatenate([1 - v.u for v, _ in samples])
    z = i.q.cutoff(margin, cost, cap)
    spent = risk(samples, z)
    assert spent <= cap + 1e-8
    return [z, spent]


def sample(seed, trained, n, rule):
    return [event(seed + 3000 + 100 * k, k, n, trained, rule)[0] for k in range(8)]


def train(seed, trained, n=1024, policies=POLICIES):
    data = {key: sample(seed, trained, n, rule) for key, rule in policies.items()}
    cap = 0.98 * risk(data["random"], 0)
    return [cap, {key: fit(v, cap) for key, v in data.items()}]


def controls(ctx, trained, z, out):
    w, act, y, x, _ = ctx
    idx = np.minimum(act, 2)
    coef, model = trained
    parts = e.channels(x, model, 1)
    r, ref, err = c.validate(parts, w, idx, y, coef)
    ctrl = c.controls(w, idx, y, coef)
    ctrl["recent"] = c.weights(h.channel(w, coef, "recent"), idx, y)
    ind = ctrl["independent"]
    shifted = i.shift(c.mix(parts, ind), parts, r[0] - ind[0])
    u = e.types(x, model[0])
    pub = e.g.general(x.x)
    labels = np.broadcast_to(np.arange(x.size), ref.shape)

    def read(val):
        return g.winner(labels, i.q.norm(val, u, pub, z))

    pred = {key: read(c.mix(parts, wgt)) for key, wgt in ctrl.items()}
    pred.update(memory=out, direct=read(ref), output=read(shifted))
    np.testing.assert_array_equal(out, pred["output"])
    return pred, max(err, float(abs(shifted - ref).max()))


def alternate(v, raw, z, x, other):
    p = np.zeros((len(v.u), x.size))
    np.put_along_axis(p, v.labels, i.q.norm(raw, v.u, v.public, z), axis=1)
    return i.boundary.rank(p, e.g.general(x.x), other)[1]


def trial(seed, k, trained, params, n=2048, policies=POLICIES):
    results = {}
    data = {}
    changes = []
    for key, rule in policies.items():
        (v, m), ctx = event(seed, k, n, trained, rule)
        z = params[1][key][0]
        results[key] = vote(v, m, z)
        data[key] = (v, m, z)
        if key == "memory":
            base = ctx
        else:
            assert np.array_equal(base[1] == 3, ctx[1] == 3)
            np.testing.assert_array_equal(base[3].x.left, ctx[3].x.left)
            changes.append(int((base[1] != ctx[1]).sum()))
    x = base[3]
    pub = e.g.general(x.x)
    left, right = results["neutral"], results["memory"]
    pred, err = controls(base, trained, params[1]["memory"][0], right)
    pred.update(results)
    pred["fixed"] = i.boundary.gate(pub, left, alternate(*data["memory"], x, left))
    pred["cross"] = i.boundary.gate(pub, right, alternate(*data["neutral"], x, right))
    assert np.array_equal(pred["fixed"] == pub, left == pub)
    assert np.array_equal(pred["cross"] == pub, right == pub)
    return c.report(x, pred, err, {"route": a.counts(base[1]), "actions": changes})


def batch(seed):
    trained = c.fit(seed)
    params = train(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
