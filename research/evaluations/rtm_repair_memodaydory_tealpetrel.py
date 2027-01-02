"""Only evaluate disputed narrow margins. Audit what a missing observation would lose."""

import json

import numpy as np
import rtm_repair_memodaydory_bronzeprion as b
import torch

f, d, w = b.f, b.d, b.w
SEEDS = range(69301001, 69301003)
MODES = ("split", "recurrent", "mlp")


def narrow(a, q):
    return (a["fact"] != a["direct"]) & (abs(q[:, 1] - q[:, 0]) <= 0.08 + 1.0e-9)


def prune(system, o, p, l):
    _, _, base, bank = system
    a = d.plans(p, l)
    x, q = f.s.features(o, p, l)
    ix = narrow(a, q)
    decisions = {"pair": a["pair"]}
    for k in MODES:
        choice = a["pair"].copy()
        if np.any(ix):
            pack = f.tensor(type(o)(*(v[ix] for v in o)), x[ix])
            delta = f.delta(base, pack, bank[k], k).numpy()
            choice[ix] = d.choose(np.column_stack((q[ix, 0], q[ix, 1] + delta)))
        decisions["gate_" + k] = choice
    return decisions, int(ix.sum())


def invariance(j, l, a):
    v = j[np.arange(len(a)), a]
    cond = v / v.sum(2, keepdims=True)
    left, c0 = d.predict(j, l, a, np.zeros_like(a))
    right, c1 = d.predict(j, l, a, np.ones_like(a))
    pair = left[:, 2] == right[:, 2]
    raw = pair & np.all(left == right, 1)
    both = raw & (c0 == c1)
    dist = both & np.all(cond[:, 0] == cond[:, 1], 1)
    return (pair, raw, both, dist), left, c0, cond[:, 0]


def audit(o, z, j, l, a):
    (pair, raw, both, dist), left, c0, posterior = invariance(j, l, a)
    actual = w.probe(o, z, a)
    ans, cls = d.predict(j, l, a, actual)
    val = j[np.arange(len(a)), a, actual]
    post = val / val.sum(1, keepdims=True)
    assert np.array_equal(ans[pair, 2], left[pair, 2])
    assert np.array_equal(ans[raw], left[raw])
    assert np.array_equal(cls[both], c0[both])
    assert np.array_equal(post[dist], posterior[dist])
    return [int(e.sum()) for e in (pair, raw, both, dist)]


def trial(seed):
    rng = np.random.default_rng(seed)
    system, other, _ = b.fit(rng, seed, MODES)
    rows = []
    for e in range(4):
        o, z = w.panel(rng, e, 256)
        p, l = d.decode(system[0], o)
        actions, jobs = prune(system, o, p, l)
        reference, _ = b.policies(system, other, o, p, l)
        assert all(np.array_equal(a, reference[k]) for k, a in actions.items())
        rows.append(
            {
                "jobs": jobs,
                "checks": {k: audit(o, z, p["avg"], l, a) for k, a in actions.items()},
            }
        )
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
