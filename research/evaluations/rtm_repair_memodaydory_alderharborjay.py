"""Route weights to successor blocks before computing their individual values."""

import json

import numpy as np
import rtm_repair_memodaydory_pinebrookmartin as f
from rtm_repair_memodaydory_pinebrookmartin import a, b, c, e, s

SEEDS = range(173301001, 173301005)
SIZES = (16, 32, 64, 96)


def job(seed, k, n):
    return f.job(seed, k, n, SIZES)


def bank(op):
    # Three taps in each orientation: 0 is shared, 1 and 2 private.
    mat = b.e.kernel(op, 5)[:, :, [4, 0, 1]]
    return np.ascontiguousarray(
        np.concatenate([mat, mat[:, :, 1:].sum(2, keepdims=True)], axis=2)
    )


def winner(labels, p):
    l, r = p[::2], p[1::2]
    high = r.max(1)
    limit = l.max(1) * high - b.d.TOL
    assert np.all(limit > 0)

    def first(names, valid):
        return np.where(valid, names, np.iinfo(names.dtype).max).argmin(1)

    row = np.arange(len(l))
    i = first(labels[::2], l * high[:, None] >= limit[:, None])
    j = first(labels[1::2], r * l[row, i, None] >= limit[:, None])
    return np.column_stack([labels[::2][row, i], labels[1::2][row, j]]).ravel()


def route(v, tab, r, fixed=False):
    n = len(v.u)
    row = np.arange(n)
    gap = np.stack([v.gap, -v.gap])
    weights = np.asarray(r)

    def reduced(key):
        return weights * (v.p * tab[gap, 0, key] + (1 - v.p) * tab[gap, 1, key])

    center = reduced(0).sum(0)
    blocks = reduced(3)
    total = center + blocks.sum(0)
    assert (total > 0).all()
    general = (1 - v.u) * total
    values = np.zeros((n, 5))
    values[:, 2] = center * v.u
    values[row, v.public] += general
    bounds = blocks * v.u + general * np.stack([v.public > 2, v.public < 2])
    start = np.zeros(n, int) if fixed else bounds.argmax(0)
    best = values[:, 2].copy()
    mask = np.zeros((2, n), bool)
    for side in (start, 1 - start):
        idx = np.flatnonzero(bounds[side, row] >= best - total * 1e-10)
        pick = side[idx]
        mask[pick, idx] = True
        delta = gap[pick, idx]
        p = v.p[idx, None]
        # Read the individual weights only on the selected rows.
        taps = p * tab[delta, 0, 1:3] + (1 - p) * tab[delta, 1, 1:3]
        col = 2 + (1 - 2 * pick[:, None]) * np.array([1, 2])
        values[idx[:, None], col] += taps * (v.u[idx] * weights[pick, idx])[:, None]
        best[idx] = np.maximum(best[idx], values[idx[:, None], col].max(1))
    # Drop public-only lower bounds on skipped blocks to avoid spurious ties.
    for ix, sl in enumerate((slice(3, 5), slice(0, 2))):
        values[~mask[ix], sl] = 0
    return winner(v.labels, values / total[:, None]), mask


def wide(parts, r):
    raw = c.mix(parts, r)
    labels = np.broadcast_to(np.arange(raw.shape[1]), raw.shape)
    return winner(labels, b.d.norm(raw))


def trial(seed, k, trained, n=2048):
    coef, model = trained
    w, u, _, act, y, x = s.observe(job(seed, k, n), model[0])
    j = np.minimum(act, 2)
    v = f.view(x, model, u)
    tab = bank(model[2])
    full = e.channels(x, model, 1)
    r, _ref, err = c.validate(full, w, j, y, coef)
    out, mask = route(v, tab, r)
    slow, fixed = route(v, tab, r, True)
    pred = {
        "memory": out,
        "direct": wide(full, c.expand(w, j, y, coef)),
        "sparse": route(v, tab, c.expand(w, j, y, coef))[0],
        "ordered": slow,
        "all": f.vote(v.labels, c.mix(f.channels(v, model[2]), r)),
    }
    for ans in pred.values():
        np.testing.assert_array_equal(out, ans)
    for name, weights in c.controls(w, j, y, coef).items():
        pred[name], which = route(v, tab, weights)
        np.testing.assert_array_equal(pred[name], wide(full, weights))
        if name == "independent":
            other = which
    counts = [
        int(mask.sum()),
        int(fixed.sum()),
        int(2 * (1 - 2 * u <= 2 * x.size * b.d.TOL).sum()),
        int(mask.size),
        int(other.sum()),
        int(np.any(mask != other, axis=0).sum()),
    ]
    return c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(act),
            "blocks": counts,
            "reads": np.bincount(mask.sum(0), minlength=3).tolist(),
        },
    )


def batch(seed):
    trained = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
