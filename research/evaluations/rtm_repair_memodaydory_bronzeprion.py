"""A lower-variance sensor model target, optionally restricted to disagreements."""

import json

import numpy as np
import rtm_repair_memodaydory_fawnmartin as f
import rtm_repair_memodaydory_hazelowl as z
import torch

w, d, s, core = f.w, f.d, f.s, f.core
SEEDS = range(68501001, 68501003)


def fit(rng, seed, modes=f.MODES):
    m = d.train(rng)
    o, dev = w.pool(rng, 1024)
    r = w.log(o, dev, rng.random(len(o.x)), 0.1)
    t = s.logged(m, o, dev, r)
    x, q, v, _ = z.gaps(
        m, o, r, w.fire(o, dev) @ np.array([2, 1]), dev.change @ np.array([2, 1])
    )
    net, _, _, batches, main = core.foundation(seed, rng)
    base = f.f.backbone(net)
    pack = f.tensor(o, x)
    y = f.f.vec(v["model"] - (q[:, 1] - q[:, 0]))
    init = [
        f.f.vec(rng.normal(0, 0.09, size=shape))
        for shape in [(8, 8)] * 3 + [(4, 8), (x.shape[1], 8), (8, 1)]
    ]
    ix = 3 * batches + torch.tensor(rng.integers(3, size=tuple(batches.shape)))
    params = {mode: f.learn(base, pack, y, init, ix, mode) for mode in modes}
    if "recurrent" in params:
        params["output"] = params["recurrent"]
    return (m, s.fit(t), base, params), z.baseline(x, q, v), core.check(net, main)


def restricted(a):
    diff = a["fact"] != a["direct"]
    return {"gate_" + k: np.where(diff, y, a["pair"]) for k, y in a.items()}


def policies(system, other, o, p, l):
    a = f.policies(system, o, p, l)
    a.update(z.policies(other, o, p, l))
    a.update(restricted(a))
    q = d.quality(p["avg"], l)
    safe = abs(q[:, 1] - q[:, 0]) > 0.08 + 1.0e-9
    for name in system[-1]:
        assert np.array_equal(a[name][safe], a["pair"][safe])
    return a, safe


def evaluate(system, other, rng, e):
    o, dev = w.panel(rng, e, 256)
    p, l = d.decode(system[0], o)
    a, safe = policies(system, other, o, p, l)
    out = d.score(o, dev, a, d.observe(o, dev, p, l, a))
    return {
        "scores": out,
        "safe": int(safe.sum()),
        "disagree": int((a["fact"] != a["direct"]).sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system, other, general = fit(rng, seed)
    return {
        "general": general,
        "env": [evaluate(system, other, rng, e) for e in range(4)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
