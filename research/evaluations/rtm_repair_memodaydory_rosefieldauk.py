"""Preserve the distribution and timing of updates, exchanging the recipients."""

import json

import numpy as np
import rtm_repair_memodaydory_springislewren as m
from rtm_repair_memodaydory_springislewren import a, b, f, lut, q, x

SEEDS = range(286301001, 286301009)
TAGS = ("exchange", "relation", "mode", "constant", "fixed")


def permutation(seed, k, n):
    assert n >= 2
    rng = a.stream(seed, 115, k)
    out = np.arange(n)
    while np.any(out == np.arange(n)):
        out = rng.permutation(n)
    return out


def prepare(seed, i, k, model):
    kind = q.u.KINDS[(i + k) % 4]
    interrupt = (i + k) % 8 >= 4
    path = m.live(
        m.release(seed, k, kind, interrupt, x.truth(seed, k)), k % 2, model, "memory"
    )
    return kind, interrupt, path


def exchange(paths, idx, coef):
    n = len(paths)
    assert sorted(idx) == list(range(n)) and np.all(idx != np.arange(n))
    states = {tag: [m.initial() for _ in paths] for tag in TAGS}
    count = np.zeros((n, 3))
    for frames in zip(*paths, strict=True):
        rates = np.stack([v.rates for v in frames])
        assert np.array_equal(np.sort(rates, 0), np.sort(rates[idx], 0))
        for i, v in enumerate(frames):
            other = rates[idx[i]]
            count[i] += abs(rates[i] - other)
            obs = m.expand(m.d.like(v.row, v.mask))
            for tag in TAGS:
                s = states[tag][i]
                mass = s * obs
                post = mass / mass.sum()
                v.predictions[tag] = m.read(post, v.mask, v.pack)
                if tag == "constant":
                    z, _ = m.transition(s, obs, 0.0, coef)
                else:
                    shift = {
                        "exchange": other,
                        "relation": np.r_[other[:2], v.rates[2]],
                        "mode": np.r_[v.rates[:2], other[2]],
                        "fixed": m.BASE,
                    }[tag]
                    z = m.direct(s, obs, shift)
                states[tag][i] = z
    return count


def batch(seeds, k, weights, model, bank, models):
    members = [prepare(seed, i, k, models[1]) for i, seed in enumerate(seeds)]
    idx = permutation(seeds[0], k, len(members))
    count = exchange([r[2] for r in members], idx, models[0])
    checked = []
    for seed, (_, _, path) in zip(seeds, members, strict=True):
        for v in path:
            m.controls(v, m.evidence(v.prior, v.mask, v.row)[1], weights, model, bank)
        checked.append(m.validate(path, models[1], q.v.c.pivot(seed, k)))
    out = []
    for i, (kind, interrupt, path) in enumerate(members):
        r = m.score(seeds[i], k, kind, interrupt, {"memory": path}, checked[i])
        r.update(donor=int(idx[i]), movement=count[i].tolist())
        out.append(r)
    return out


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    models = m.fit(seeds[0] + 50000)
    reports = list(
        zip(
            *(batch(seeds, k, weights, model, bank, models) for k in range(8)),
            strict=True,
        )
    )
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [coef.tolist() for coef in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
