"""Edit the first sign while holding the action trace and later measurements fixed."""

import json

import numpy as np
import rtm_repair_memodaydory_elmswallow as b

t, s, h, e, f, c = b.t, b.s, b.h, b.e, b.f, b.t.c
SEEDS = range(91501001, 91501009)


def next_prior(rows):
    if len(rows) == 0:
        return s.a.PRIOR
    return b.update(s.a.PRIOR, rows)[0]


def operator(rows):
    mat = np.eye(81)
    for x in rows:
        mat = (31 * mat + mat.sum(1, keepdims=True) * s.a.PRIOR) * x
        mat /= mat.max()
    return mat


def assess(rng, m, k, wires, i, j):
    v, g, first = t.past(rng, wires, i, j)
    _, r, _, base = b.run(m, k, v, g, first, "future")
    idx = np.flatnonzero(r.y)
    assert len(idx)
    pos = int(idx[-1])
    lo = 8 * (pos // 8)
    prev = next_prior(base[:lo])
    left = next_prior(base[:pos])
    mat = operator(base[pos + 1 :])
    uu, obs, q = t.future(rng, wires, j, 96)
    q = t.execute(uu, q, q.j)

    def pick(record):
        seen = e.first(record)
        _, z = b.block(v, seen, slice(lo, lo + 8))
        u = e.posterior(m, z)[1]
        info = t.mi(t.quantities(u, g[lo : lo + 8], k, prev, t.possible(m, z)))
        return t.choose(z, info)[pos - lo]

    assert pick(r) == r.j[pos]
    saved = {}
    scores = {}
    choices = {}
    work = base.copy()
    error = 0.0
    for name, y in (
        ("source", r.y[pos]),
        ("edit", -r.y[pos]),
        ("drop", c.CANCEL),
        ("edit", -r.y[pos]),
        ("source", r.y[pos]),
        ("late", 0),
    ):
        val = r.y.copy()
        val[pos] = y
        log = r._replace(y=val)
        assert log.i is r.i and log.j is r.j and log.z is r.z
        choices[name] = int(pick(log) != r.j[pos])
        _, single = b.block(v, log, slice(pos, pos + 1))
        work[pos] = e.likelihood(m, k, single, g[pos : pos + 1])[0]
        assert np.array_equal(work, e.likelihood(m, k, log, g))
        w = h.change(work, initial=s.a.PRIOR)
        z = h.unit((left * work[pos]) @ mat)
        error = max(error, abs(w - z).max())
        values = b.a.read(m, q, obs, s.table(k, w))
        _, side, last = c.query(uu, uu.task)
        ans = c.infer(c.take(values, uu.task), side, last)
        snap = [x.tobytes() for x in (work, w, values, ans)]
        if name in saved:
            assert snap == saved[name]
        scores[name] = values
        saved[name] = snap
    assert error < 1e-11

    def num(x, y):
        return int(
            (
                (c.take(scores[x], uu.task) >= 0) != (c.take(scores[y], uu.task) >= 0)
            ).sum()
        )

    return {
        "scores": h.grade(uu, scores, "source"),
        "error": float(error),
        "counts": [
            choices["edit"],
            choices["drop"],
            num("edit", "source"),
            num("drop", "late"),
        ],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = t.train(rng)
    k = f.kernel(rho)
    wires = f.links(rng)
    return [assess(rng, m, k, wires, i, j) for i, j in t.PATHS]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
