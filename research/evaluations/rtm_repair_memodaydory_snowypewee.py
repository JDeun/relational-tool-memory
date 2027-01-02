"""Select a fixed second action after integrating all potential first responses."""

import json

import numpy as np
import rtm_repair_memodaydory_foggyrail as a

t, s, d, h, f, e = a.t, a.s, a.d, a.h, a.f, a.e
SEEDS = range(91701001, 91701033)


def plan(m, r, g, q, tab):
    prior, present = e.posterior(m, r)
    before = t.mass(prior, g, tab)
    probs = t.possible(m, r)
    expected = 0
    best = 0
    ids = np.arange(len(g))
    for y in (-1, 0, 1):
        ll = d.likelihood(m, r.i, np.full(len(g), y), 1.0)[:, e.FLIP]
        raw = before * ll
        val = t.utility(d.norm(raw), q, m, probs) * raw.sum(1, keepdims=True)
        expected = expected + val
        best = best + val[ids, t.choose(r, val)]
    fixed = t.choose(r, expected)
    gap = best - expected[ids, fixed]
    assert gap.min() > -1e-11
    acts = {
        "fixed": fixed,
        "adaptive": t.choose(r, t.utility(t.mass(present, g, tab), q, m, probs)),
        "blind": t.choose(r, t.utility(present, q, m, probs)),
        "hide": t.choose(r, t.utility(before, q, m, probs)),
        "random": r.j,
    }
    return acts, gap


def assess(m, k, w, v, g, r):
    tab = s.table(k, w)
    ids, gap = plan(m, r, g, v.task, tab)
    scores = {key: a.read(m, t.execute(v, r, j), g, tab) for key, j in ids.items()}
    scores["first"] = a.read(m, r, g, tab)
    return {
        "scores": h.grade(v, scores, "fixed"),
        "gap": float(4 * gap.sum()),
        "diff": int((ids["adaptive"] != ids["fixed"]).sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = t.train(rng)
    k = f.kernel(rho)
    wires = f.links(rng)
    return [
        assess(m, k, *t.experiment(rng, m, k, wires, i, j, 128)) for i, j in t.PATHS
    ]


def study(seeds=SEEDS):
    return h.report([trial(seed) for seed in seeds], seeds, "adaptive", 128)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
