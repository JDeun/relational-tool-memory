"""Learn a common cause of delivered sign and tool response."""

import json
from copy import copy

import numpy as np
from rtm_repair_memodaydory_birchmoorauk import a, d, f, g, h, s, t

SEEDS = range(187301001, 187301005)


def noise(task, seed):
    # This function belongs to the simulator. Neither T nor the individual error rates leave it.
    rate = 0.05 + 0.90 * task._cause
    return np.where(
        np.random.default_rng(seed).random(len(rate)) < (1 + rate) / 2, 1.0, -1.0
    )


def learn(seed, k, n=512):
    device = d.job(seed + 3000, k, n)
    record = device.observe()
    ref = np.random.default_rng(seed + 4000).choice([-1.0, 1.0], len(record.d))
    returned = ref * noise(device, seed + 6000)
    return fit(record.d, ref * returned)


def fit(hist, bits):
    a0, b0 = np.linalg.lstsq(
        np.column_stack([np.ones_like(hist), hist]), bits, rcond=None
    )[0]
    p, q = np.clip([a0 + b0, a0 - b0], -0.995, 0.995)
    return float((p + q) / 2), float((p - q) / 2), float(bits.mean())


def compose(coef, take, r, b):
    x = np.where(take, r, 1.0)
    y = np.where(take, b, 0.0)
    return coef[:, :, None] * x + coef[::-1, :, None] * y


def evaluate(w, act, y, v, trained, S, coef):
    idx = np.minimum(act, 2)
    paths = h.project(v, trained[1][2], S)
    full = h.project(v, trained[1][2], S, True)
    r, ref, err = a.c.validate(full, w, idx, y, coef)
    raw = a.c.mix(paths, r)
    ind = a.c.weights(a.h.channel(w, coef, "independent"), idx, y)
    none = a.c.weights(a.h.channel(w, coef, "memory"), idx, 0 * y)
    recent = a.c.weights(
        a.h.channel(w._replace(z=w.z._replace(q=np.zeros_like(w.z.q))), coef, "memory"),
        idx,
        y,
    )
    ctrl = {
        "recent": recent,
        "none": none,
        "independent": ind,
        "reverse": a.c.weights(
            a.h.channel(w, coef * np.array([1, -1])[:, None, None], "memory"), idx, y
        ),
    }
    pred = {key: g.vote(a.c.mix(paths, wt)) for key, wt in ctrl.items()}
    out = a.i.shift(a.c.mix(paths, ind), paths, r[0] - ind[0])
    pred.update(memory=g.vote(raw), direct=g.vote(ref), output=g.vote(out))
    for x in (ref, out):
        err = max(err, float(abs(a.f.b.d.norm(raw) - a.f.b.d.norm(x)).max()))
    for key in ("direct", "output"):
        np.testing.assert_array_equal(pred[key], pred["memory"])
    states = []
    for rec in (w, t.edit(w), w, t.edit(w)):
        weights = a.c.weights(a.h.channel(rec, coef, "memory"), idx, y)
        states.append((np.asarray(weights), g.vote(a.c.mix(paths, weights))))
    for x, z in zip(states[:2], states[2:]):
        for p, q in zip(x, z):
            np.testing.assert_array_equal(p, q)
    pred["after"] = states[1][1]
    return pred, err


def trial(
    seed,
    k,
    trained,
    n=256,
):
    bias, slope, mean = learn(seed, k)
    R, _ = d.graph(seed, k, (0.35, 0.65, 0.84, 0.96)[k // 2])
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    w, u, _, _, q = st
    safe = f.certificate(u, R)
    probe = copy(task)
    ctx, v, r = s.finish(task, trained, st, np.where(safe, 3, q))
    first = g.vote(a.c.mix(h.project(v, trained[1][2], R), r))
    S, law = d.graph(seed + 12000, k, 0.16)
    take = safe & t.active(u, task.size) & ~f.certificate(u, S)
    assert not (take & (ctx[1] < 3)).any()
    late = np.where(take, q, 3)
    obs = probe.ask(late) if take.any() else np.zeros_like(u)
    y = np.where(take, obs * noise(task, seed + 22000), ctx[2])
    act = np.minimum(late, ctx[1])
    coef = compose(trained[0], take, bias, slope)
    pred, err = evaluate(w, act, y, v, trained, S, coef)
    paths = h.project(v, trained[1][2], S)
    for name, val in {
        "plug": bias + slope * w.d,
        "constant": mean,
        "unscaled": 1,
    }.items():
        wt = a.c.weights(st[3], np.minimum(act, 2), np.where(take, val * y, y))
        pred[name] = g.vote(a.c.mix(paths, wt))
    pred["omitted"] = g.vote(a.c.mix(paths, r))
    peer = d.job(seed, k, n)
    ctrl, view, wr = s.finish(peer, trained, s.start(peer, trained), q)
    np.testing.assert_array_equal(
        first, g.vote(a.c.mix(h.project(view, trained[1][2], R), wr))
    )
    pred["full"] = g.vote(a.c.mix(h.project(view, trained[1][2], S), wr))
    info = {
        "route": a.a.counts(act),
        "weight": [bias, slope, mean],
        "timing": [
            int((ctrl[1] < 3).sum()),
            int((ctx[1] < 3).sum()),
            int(take.sum()),
            int((act < 3).sum()),
        ],
    }
    return h.report(task, seed + 12000, law, pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
