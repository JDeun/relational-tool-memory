"""Select each real second request using only completed earlier blocks."""

import json

import numpy as np
import rtm_repair_memodaydory_foggyrail as a

t, e, f, s, h = a.t, a.e, a.f, a.s, a.h
SEEDS = range(91301001, 91301013)


def block(dev, r, sl):
    def cut(x):
        return tuple(v[sl] for v in x)

    v = t.c.Device(
        dev.sign[sl],
        dev.kind[sl],
        dev.fault[sl],
        cut(dev.history),
        cut(dev.drive),
        dev.task[sl],
        dev.change[sl],
        cut(dev.final),
    )
    return v, f.p.Event(v.history, *cut(r[1:]))


def update(w, rows):
    for row in rows:
        w = h.unit(w * row)
        last = w
        w = (31 * w + s.a.PRIOR) / 32
    return w, last


def run(m, k, v, g, r, policy):
    w = s.a.PRIOR
    ids = []
    evidence = []
    information = 0.0
    for i in range(0, len(g), 8):
        sl = slice(i, i + 8)
        dev, first = block(v, r, sl)
        before, present = e.posterior(m, first)
        probs = t.possible(m, first)
        actual = t.mi(t.quantities(present, g[sl], k, w, probs))
        if policy == "future":
            act = t.choose(first, actual)
        elif policy == "planned":
            act = t.choose(first, t.mi(t.quantities(before, g[sl], k, w, probs)))
        elif policy == "current":
            act = a.select(m, first, g[sl], dev.task, s.table(k, w))
        else:
            assert policy == "random"
            act = first.j
        rec = t.execute(dev, first, act)
        rows = e.likelihood(m, k, rec, g[sl])
        information += actual[np.arange(len(act)), act].sum()
        w, last = update(w, rows)
        ids.append((act, rec.z))
        evidence.append(rows)
    log = r._replace(
        j=np.concatenate([z[0] for z in ids]), z=np.concatenate([z[1] for z in ids])
    )
    book = np.concatenate(evidence)
    assert np.allclose(last, h.change(book, initial=s.a.PRIOR), atol=1e-13, rtol=0)
    assert np.array_equal(book, e.likelihood(m, k, log, g))
    return last, log, float(information), book


def assess(rng, m, k, wires, before, after):
    v, g, r = t.past(rng, wires, before, after)
    out = {
        name: run(m, k, v, g, r, name)
        for name in ("future", "planned", "current", "random")
    }
    weights = {key: u[0] for key, u in out.items()}
    weights.update(
        first=s.trust(m, k, r, g),
        passive=h.change(f.evidence(e.posterior(m, r)[0], g, k), initial=s.a.PRIOR),
        ignore=h.E[40],
    )
    dev, obs, start = t.future(rng, wires, after, 128)
    log = t.execute(dev, start, start.j)
    scores = {key: a.read(m, log, obs, s.table(k, w)) for key, w in weights.items()}
    return {
        "scores": h.grade(dev, scores, "random"),
        "info": {key: u[2] for key, u in out.items()},
        "diff": {
            key: int((u[1].j != out["future"][1].j).sum()) for key, u in out.items()
        },
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = t.train(rng)
    k = f.kernel(rho)
    wires = f.links(rng)
    return [assess(rng, m, k, wires, i, j) for i, j in t.PATHS]


def study(seeds=SEEDS):
    return h.report([trial(i) for i in seeds], seeds, "future", 128)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
