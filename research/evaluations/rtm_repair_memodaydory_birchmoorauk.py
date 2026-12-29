"""Use sparse reference bits after an unobserved change of polarity."""

import json
from copy import copy

import numpy as np
from rtm_repair_memodaydory_redhillmagpie import a, d, f, g, h, s, t

SEEDS = range(186701001, 186701005)


def recent(bits):
    return bits[:, -4:].mean(1)


def samples(seed):
    before = np.array([0.85, 0.35, -0.28, -0.76])
    after = before * np.where(np.random.default_rng(seed + 1000).random(4) < 0.3, -1, 1)
    rng = np.random.default_rng(seed + 11000)
    ref = rng.choice([-1, 1], (4, 16))
    mu = np.column_stack([before] * 12 + [after] * 4)
    observed = ref * np.where(rng.random(ref.shape) < (1 + mu) / 2, 1, -1)
    return ref * observed, after


def transmit(mask, obs, seed, estimate):
    bits, law = samples(seed)
    labels = np.random.default_rng(seed + 13000).integers(4, size=len(mask))
    z = np.zeros_like(obs)
    z[mask] = obs[mask] * np.where(
        np.random.default_rng(seed + 22000).random(mask.sum())
        < (1 + law[labels[mask]]) / 2,
        1,
        -1,
    )
    r = estimate(bits)[labels]
    exact = sum(sign * (1 + sign * z * r) * 0.5 for sign in (-1.0, 1.0))
    np.testing.assert_allclose(r * z, exact, atol=1e-15)
    return {
        "memory": r * z,
        "unscaled": z,
        "positive": np.maximum(r, 0) * z,
        "expanded": exact,
        "pooled": bits.mean(1)[labels] * z,
        "fresh": recent(bits)[labels] * z,
        "old": bits[:, :12].mean(1)[labels] * z,
    }, [int((r[mask] < 0).sum()), int((r[mask] == 0).sum()), int((r[mask] > 0).sum())]


def trial(seed, k, trained, n=256, estimate=recent):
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
    received, linkstats = transmit(take, obs, seed, estimate)
    act = np.minimum(late, ctx[1])
    paths = h.project(v, trained[1][2], S)
    pred = {}
    for name, signal in received.items():
        state = w, act, np.where(take, signal, ctx[2]), ctx[3], ctx[4]
        wt = t.state(state, trained)
        if name == "memory":
            pred, err = h.evaluate(state, v, wt, trained, S)
        else:
            pred[name] = g.vote(a.c.mix(paths, wt))
    np.testing.assert_array_equal(pred["expanded"], pred["memory"])
    pred["omitted"] = g.vote(a.c.mix(paths, r))
    peer = d.job(seed, k, n)
    ctrl, view, wr = s.finish(peer, trained, s.start(peer, trained), q)
    np.testing.assert_array_equal(
        first, g.vote(a.c.mix(h.project(view, trained[1][2], R), wr))
    )
    pred["full"] = g.vote(a.c.mix(h.project(view, trained[1][2], S), wr))
    info = {
        "route": a.a.counts(act),
        "link": linkstats,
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
