"""Policy changes under matched actions and an invariant exact reader."""

import json

import numpy as np
import rtm_repair_memodaydory_tawnycrake as t

h, s, e, f, c, d = t.h, t.s, t.e, t.f, t.c, t.d
SEEDS = range(91101001, 91101017)


def select(m, r, g, q, tab):
    u = e.posterior(m, r)[1]
    return t.choose(r, t.utility(t.mass(u, g, tab), q, m, t.possible(m, r)))


def read(m, r, g, tab):
    post = e.posterior(m, r)[1]
    return s.joint(post, m.target[e.FLIP], g, tab)


def assess(m, k, w, v, g, r):
    tab = s.table(k, w)
    plain = s.table(k, h.E[40])
    before, present = e.posterior(m, r)
    probs = t.possible(m, r)
    post = t.mass(present, g, tab)
    value = t.utility(post, v.task, m, probs)
    actions = {
        "random": r.j,
        "current": t.choose(r, value),
        "planned": t.choose(r, t.utility(t.mass(before, g, tab), v.task, m, probs)),
        "blind": t.choose(r, t.utility(present, v.task, m, probs)),
        "future": t.choose(r, t.mi(t.quantities(present, g, k, w, probs))),
    }
    records = {key: t.execute(v, r, j) for key, j in actions.items()}
    scores = {key: read(m, log, g, tab) for key, log in records.items()}
    scores.update(first=read(m, r, g, tab), ignore=read(m, records["blind"], g, plain))
    ids = np.arange(len(g))
    changes = {
        key: int((act != actions["current"]).sum()) for key, act in actions.items()
    }
    benefit = {
        key: float((value[ids, actions["current"]] - value[ids, act]).sum())
        for key, act in actions.items()
    }
    assert min(benefit.values()) >= -1.0e-10
    return {
        "scores": h.grade(v, scores, "random"),
        "changes": changes,
        "benefit": benefit,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = t.train(rng)
    k = f.kernel(rho)
    wires = f.links(rng)
    return [
        assess(m, k, *t.experiment(rng, m, k, wires, a, b, 128)) for a, b in t.PATHS
    ]


def study(seeds=SEEDS):
    return h.report([trial(i) for i in seeds], seeds, "current", 128)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
