"""Move an unlabeled joint reset estimate inside the computation and check exact pruning."""

import json

import numpy as np
import rtm_repair_memodaydory_mistfordfinch as b
from rtm_repair_memodaydory_mistfordfinch import a, c, d, r

SEEDS = range(163101001, 163101005)


def config(k):
    return (6, 8, 12, 16)[k // 2], r.NEG if k % 2 else r.POS


def shortlist(y):
    mask = y[:, 0] > 0
    i, j = np.nonzero(mask)
    count = np.bincount(i, minlength=len(y))
    assert count.max() <= 3
    pos = np.arange(len(i)) - (count.cumsum() - count)[i]
    keys = np.zeros((len(y), 4), int)
    keys[i, pos] = j
    keys[:, 3] = np.where(mask, -1.0, y[:, 1]).argmax(1)
    return np.take_along_axis(y, keys[:, None], 2)


def sparse(rows, pi, inside=True):
    x, y = rows[::2], rows[1::2]
    h = x.swapaxes(1, 2) @ pi
    if inside:
        h = np.maximum(0, h)
    best = (h @ shortlist(y)).max(2)
    peak = best.max(1)
    total = (h.sum(1) * y.sum(2)).sum(1)
    cutoff = peak - d.TOL * total
    left = (best >= cutoff[:, None]).argmax(1)
    v = h[np.arange(len(y)), left]
    right = ((v[:, None] @ y)[:, 0] >= cutoff[:, None]).argmax(1)
    return np.column_stack([left, right]).ravel(), peak


def residual(rows, pi):
    x, y = rows[::2].swapaxes(1, 2), rows[1::2]
    return b.answer((x @ r.FLAT + x @ (pi - r.FLAT)) @ y)


def output(rows, pi):
    z = rows.sum(2, keepdims=True)
    return b.answer(b.direct(rows / np.where(z > 0, z, 1.0), pi))


def trial(seed, k, model, n=2048):
    size, actual = config(k)
    K = model[2].kernel
    pi = r.fit(seed, size, actual, K)["memory"]
    t = b.Episode(seed, n, size, actual)
    t.observe()
    vals, p, pc, u = b.features(t, model)

    def raw(p, u):
        return b.channels(t.x, t.inv, K, vals, p, u)

    rows = raw(p, u)
    memory, peak = sparse(rows, pi)
    ref = b.direct(rows, pi)
    err = float(abs(ref.max((1, 2)) - peak).max())
    assert err < 2.0e-12
    pred = {
        "memory": memory,
        "direct": sparse(rows, pi, False)[0],
        "dense": b.answer(ref),
        "residual": residual(rows, pi),
    }
    for v in pred.values():
        np.testing.assert_array_equal(v, memory)
    pred.update(
        output=output(rows, pi),
        unlink=b.answer(b.direct(rows, b.independent(pi))),
        invert=b.answer(b.direct(rows, pi[:, ::-1])),
    )
    for tag, s, w in [
        ("remove", p * 0 + 0.5, u),
        ("reverse", 1 - p, u),
        ("no_type", p, c.u(t.task, model[0], 0.5)),
        ("flip_type", p, c.u(t.task, model[0], 1 - pc)),
    ]:
        pred[tag] = b.answer(b.direct(raw(s, w), pi))
    return t.evaluate(
        pred,
        error=err,
        tied=int((rows[1::2, 0].sum(1) == 0).sum()),
        changed=int((memory != pred["output"]).sum()),
        conflict=int((memory != pred["unlink"]).sum()),
    )


def batch(seed):
    model = b.fit(seed)
    return [0, [trial(seed + 100 * k, k, model) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
