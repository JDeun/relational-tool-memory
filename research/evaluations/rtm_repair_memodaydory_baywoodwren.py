"""Score all possible actions with asymmetric source beliefs."""

import json

import numpy as np
import rtm_repair_memodaydory_limegrovehawk as t
from rtm_repair_memodaydory_limegrovehawk import a, i

SEEDS = range(180901001, 180901005)


def entries(p, k):
    def value(j, l):
        return p * k[j, l] + (1 - p) * k[l, j]

    return (
        value(-1, 0),
        value(0, 1),
        value(0, -1),
        value(1, 0),
        value(-1, 1),
        value(1, -1),
    )


def block(A, B, u, mode, p, k):
    r, s, l, d, e, f = entries(p, k)
    zero = np.maximum(
        (A + B) * ((1 - u) * np.trace(k) + u * k[1, 1]),
        u * np.maximum(A, B) * max(k[0, 0], k[-1, -1]),
    )

    def wing(x, y):
        G = (1 - u) * (x * (r + s) + y * (l + d))
        lo = u * x * r
        hi = u * y * l
        one = np.maximum(
            np.maximum(lo, hi),
            np.maximum(u * x * s + mode * G, u * y * d + (1 - mode) * G),
        )
        H = (1 - u) * (x * e + y * f)
        two = np.maximum(u * x * e + mode * H, u * y * f + (1 - mode) * H)
        return one + two

    return zero + wing(A, B) + wing(B, A)


def score(rows, u, probs, k):
    v = np.asarray(list(a.j.v.branches(rows)))
    return 0.25 * sum(
        block(v[:, 0], v[:, 1], u, mode, p, k) for mode, p in enumerate(probs)
    ).sum(0)


def selector(w, u, log, model, coef):
    return i.m.b.pick(
        score(
            a.h.channel(w, coef, "memory"),
            u,
            a.j.source(log, model[1]),
            model[2].kernel,
        )
    )


def trial(seed, k, trained, z, n=2048):
    err = []

    def rule(w, u, log, model, coef):
        out = score(
            a.h.channel(w, coef, "memory"),
            u,
            a.j.source(log, model[1]),
            model[2].kernel,
        )
        ref = i.score(w, u, log, model, coef)[0]
        err.append(float(abs(out - ref).max()))
        choice = i.m.b.pick(out)
        np.testing.assert_array_equal(choice, i.m.b.pick(ref))
        return choice

    table = i.m.compile_table(trained[1][2])
    row = t.trial(
        seed,
        k,
        trained,
        z,
        n,
        lambda h: rule,
        {"neutral": i.m.policy(table), "random": None},
    )
    assert row["info"]["drift"] == [0] * 4
    row["error"] = max(*err, row["error"])
    assert row["error"] < 2e-12
    return row


def batch(seed):
    trained = a.c.fit(seed)
    params = t.fit(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params[1]) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
