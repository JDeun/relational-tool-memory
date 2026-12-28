"""Exact bivariate evidence polynomial for a pair of precommitted interventions."""

import json

import numpy as np
import rtm_repair_memodaydory_ebonyjay as e

d, m, h, g, f, a, p = e.d, e.m, e.h, e.g, e.f, e.a, e.p
SEEDS = range(79101001, 79101006)


def select(s, param):
    v = g.values(s, param)["pair"].round(12)
    one = v.argmax(1)
    other = np.where((np.arange(8) // 2) == one[:, None] // 2, -np.inf, v)
    return one, other.argmax(1)


def prepare(s, param, one, two):
    if (one // 2 == two // 2).any():
        raise ValueError("distinct slots required")
    emit = f.law(param, 7)[0][..., 1:].reshape(*s.shape[1:3], 8).transpose(2, 0, 1)

    def factor(ids):
        return emit[ids, :, :, None] * a.SIGN.T[ids // 2, None, None, :]

    v, w = factor(one), factor(two)

    def row(cur):
        return f.read(cur @ param[1], param).reshape(len(s), 12)

    table = [s * v, s * w, s * v * w]
    return np.column_stack(
        [row(s), *(row(z) for z in table), *(z.sum((1, 2, 3)) for z in table)]
    )


def read(data, x, y):
    weight = np.stack((x, y, x * y), 1)
    den = 1 + (weight * data[:, 48:]).sum(1)
    assert (den > 0).all()
    numer = data[:, :12] + (data[:, 12:48].reshape(-1, 3, 12) * weight[:, :, None]).sum(
        1
    )
    return (numer / den[:, None]).reshape(-1, 4, 3)


def assess(w, param):
    s = f.track(d.prefix(w), param)
    one, two = select(s, param)
    data = prepare(s, param, one, two)
    assert data.shape == (len(s), 51)
    op = d.actions(one)
    op[np.arange(len(s)), -1, two // 2] = 1 + two % 2
    history = m.evidence(h.record(w, op))
    last = history[:, -1].sum(2)
    x, y = [last[np.arange(len(s)), i // 2] for i in (one, two)]
    full = f.read(f.track(history, param), param)
    compact = read(data, x, y)
    first = read(data, x, y * 0)
    second = read(data, x * 0, y)
    add = (first + second - read(data, x * 0, y * 0)).clip(-1, 1)
    scores = {
        k: p.take(z, w.task)
        for k, z in {
            "first": first,
            "full": full,
            "compact": compact,
            "add": add,
        }.items()
    }
    return {
        "scores": m.grade(w.task, h.query(w), scores, "first"),
        "error": float(abs(full - compact).max()),
        "sign": int((np.sign(full) != np.sign(compact)).sum()),
        "arrive": [int(abs(r).sum()) for r in (x, y, x * y)],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param = d.train(rng)
    return [assess(d.draw(rng, 128, mode), param) for mode in d.MODES]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
