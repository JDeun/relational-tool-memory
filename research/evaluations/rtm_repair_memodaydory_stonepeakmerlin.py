"""Compile upper envelopes for the nonpublic part of an action score."""

import itertools
import json

import numpy as np
import rtm_repair_memodaydory_meadowcreekwren as base
from rtm_repair_memodaydory_meadowcreekwren import c, f, h, j

SEEDS = range(178701001, 178701005)


def envelope(b, s):
    cuts = [0.0, 1.0]
    for i, k in itertools.combinations(range(len(b)), 2):
        if s[i] != s[k]:
            z = (b[k] - b[i]) / (s[i] - s[k])
            if 0 < z < 1:
                cuts.append(z)
    x = np.unique(cuts)
    mid = (x[1:] + x[:-1]) * 0.5
    winner = (b + mid[:, None] * s).argmax(1)
    change = np.r_[True, winner[1:] != winner[:-1]]
    w = winner[change]
    return x[:-1][change][1:], b[w], s[w]


def compile_table(op):
    tab = f.b.e.kernel(op, 5).mean(1)
    curves = []
    for mode, g in itertools.product((0, 1), range(-2, 3)):
        up = tab[g % 5, (f.DELTA - 1) % 5]
        down = tab[-g % 5, (-f.DELTA - 1) % 5]
        pos = mode * g + 2
        slope = up - down
        eligible = np.arange(5) != pos
        curves.append(
            (
                down[pos],
                slope[pos],
                down.sum(),
                slope.sum(),
                *envelope(down[eligible], slope[eligible]),
            )
        )
    return curves


def score(rows, u, curves):
    w = np.asarray(list(j.v.branches(rows)))
    L = w.sum(1)
    t = w[:, 0] / L
    total = np.zeros_like(t)
    for b, s, m, h0, cuts, k, d in curves:
        ix = np.searchsorted(cuts, t)
        best = k[ix] + d[ix] * t
        pub = u * (b + s * t) + (1 - u) * (m + h0 * t)
        total += np.maximum(pub, u * best)
    return 0.25 * (total * L).sum(0)


def pick(x):
    return (x >= x.max(0) - 1e-12).argmax(0)


def trial(seed, k, trained, cache, scorer=score, n=2048):
    errors = []

    def rule(w, u, log, model, coef):
        rows = h.channel(w, coef, "memory")
        out = scorer(rows, u, cache)
        for value in (0.0, 0.25):
            prob = u / (1 + value * (1 - u))
            dense = j.values(w, prob, log, model, coef, "neutral")
            actual = out if value == 0 else scorer(rows, prob, cache)
            errors.append(float(abs(dense - actual).max()))
            np.testing.assert_array_equal(pick(actual), pick(dense))
        return pick(out)

    (v, raw), ctx = base.event(seed, k, n, trained, rule)
    out = base.vote(v, raw, 0)
    pred, err = base.controls(ctx, trained, 0, out)
    return c.report(ctx[3], pred, max(err, *errors), {"route": base.a.counts(ctx[1])})


def batch(seed):
    trained = c.fit(seed)
    table = compile_table(trained[1][2])
    return [
        [len(v[-1]) for v in table],
        [trial(seed + 100 * k, k, trained, table) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
