"""Estimate the expected squared-error reduction on every other informative event."""

import json
from math import comb

import numpy as np
from rtm_repair_memodaydory_elmhavenjay import (
    agent,
    candidates,
    columns,
    mixture,
    predict,
    src,
    u,
)

SEEDS = range(229901001, 229901005)


def group(t, visible):
    o = t[0] if len(t) else np.zeros(t.shape[1], bool)
    a = t ^ o
    if not len(t):
        return a[:, :1], np.array([t.shape[1]]), (visible ^ o).mean(1, keepdims=True)
    _, ids, inv, m = np.unique(
        np.packbits(a, axis=0),
        axis=1,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    v = np.zeros((len(m), len(visible)))
    np.add.at(v, inv.ravel(), (visible ^ o).T)
    return a[:, ids], m, v.T / m


def restore(t, y, visible, variance=False):
    a, m, f = group(t, visible)
    n = len(y)
    k = int(y.sum())
    i = a.sum(0)
    b = y.astype(int) @ a
    lik = np.array(
        [
            1 / ((q + 1) * comb(q, r) * (n - q + 1) * comb(n - q, k - r))
            for q, r in zip(i.tolist(), b.tolist(), strict=True)
        ]
    )
    p = f * ((1 + b) / (2 + i)) + (1 - f) * ((1 + k - b) / (2 + n - i))
    w = m * lik * ((1 - 0.8) / t.shape[1])
    base = 0.8 / ((n + 1) * comb(n, k))
    if variance:
        return (
            (f * (1 - f))
            @ (w * ((1 + b) / (2 + i) - (1 + k - b) / (2 + n - i)) ** 2)
            / (w.sum() + base + (k == 0))
        )
    return (p @ w + base * (1 + k) / (2 + n)) / (w.sum() + base + (k == 0))


def balance(pool, bit):
    a, b = pool[~bit], pool[bit]
    n = min(len(a), len(b))
    return np.r_[np.column_stack([a[:n], b[:n]]).ravel(), a[n:], b[n:]]


def score(x, y, idx, left, observed, suspect):
    full = columns(x)
    vals = []
    for z, obs in zip(idx, observed, strict=True):
        keep = y[z] != 0
        error = obs[keep] != y[z][keep]
        t = full[z[keep]]
        pr = restore(t, error, full[left])
        np.testing.assert_allclose(
            pr, mixture(t, error, full[left], 0.8)[0], atol=2e-14, rtol=0
        )
        if not vals:
            stat = [
                len(error),
                int(error.sum()),
                len(group(t, full[left])[1]),
                int((~np.isin(z, suspect)).sum()),
            ]
        vals.append(pr)
    z, obs = idx[0], observed[0]
    keep = y[z] != 0
    error = obs[keep] != y[z][keep]
    old, _ = predict(x[z][keep], error, x[left])
    _, ids = candidates(x[suspect])
    return np.stack([*vals, old[2], old[3]]), stat + [len(ids), len(error)]


def information(t, y, bits, valid):
    scores = np.full(len(valid), -1.0)
    if not valid.any():
        return scores
    codes = bits[valid].astype(int) @ (1 << np.arange(6))
    freq = np.bincount(codes, minlength=64)
    grid = columns((np.arange(64)[:, None] & (1 << np.arange(6))) != 0)
    design = np.column_stack((grid, np.zeros(64, bool))).astype(float)
    n, k = len(y), int(y.sum())
    count = np.r_[t.sum(0), 0]
    pos = np.r_[y.astype(int) @ t, 0]
    w = np.array(
        [
            1 / ((i + 1) * comb(i, b) * (n - i + 1) * comb(n - i, k - b))
            for i, b in zip(count.tolist(), pos.tolist(), strict=True)
        ]
    )
    w[:-1] *= 0.2 / t.shape[1]
    w[-1] *= 0.8
    w /= w.sum() + int(k == 0)
    a = (1 + pos) / (2 + count)
    b = (1 + k - pos) / (2 + n - count)
    mean = design * (a - b) + b
    p = mean @ w
    cov = (mean * w) @ mean.T - np.outer(p, p)
    for mask, mu, h in ((design, a, count), (1 - design, b, n - count)):
        cov += (mask * (w * mu * (1 - mu) / (h + 3))) @ mask.T
    value = ((cov**2) @ freq - np.diag(cov) ** 2) / (p * (1 - p))
    scores[valid] = np.round(np.maximum(value[codes], 0), 12)
    return scores


def select(t, x, y, first, free, clean, mode, cap):
    ids = first.copy()
    obs = clean[ids]
    left = balance(free, x[free, 0]) if mode == 2 else free
    while len(ids) < cap:
        n = 8 if mode in (0, 3) else cap - len(ids)
        if mode in (0, 3):
            ok = y[ids] != 0
            hist = t[ids[ok]], y[ids[ok]] != obs[ok]
            priority = (
                information(*hist, x[left], y[left] != 0)
                if mode == 0
                else restore(*hist, t[left], True)
            )
            pick = np.argsort(-priority, kind="stable")[:n]
        elif mode == 4:
            pick = np.argsort(y[left] == 0, kind="stable")[:n]
        else:
            pick = np.arange(n)
        nxt = left[pick]
        left = np.delete(left, pick)
        ids = np.r_[ids, nxt]
        obs = np.r_[obs, clean[nxt]]
    return ids, obs


def device(s, k, kind, trace=None):
    R, _, _, _, ask, _ = agent.device(s, k, True)
    x, _, clean = u.collect(s, R, ask, 768, 6)
    level = int(src.net.fresh(s - 100 * k, 41).permutation(8)[k] // 2)
    lo, hi = ((0, 0), (1, 85), (86, 170), (171, 256))[level]
    size = 3 * int(src.net.fresh(s, 42).integers(lo, hi + 1))
    which = sorted(src.net.fresh(s, 46).choice(6, kind, replace=False).tolist())
    cond = np.logical_xor.reduce(x[:, which], axis=1, initial=False)
    priority = src.net.fresh(s, 38).exponential(size=768) / np.where(cond, 7.0, 1.0)
    y = clean.copy()
    y[np.argsort(priority, kind="stable")[:size]] *= -1
    split = src.net.fresh(s, 47).permutation(768)
    left = split[:192]
    pool = split[192:]
    valid = left[y[left] != 0]
    order = src.net.fresh(s, 43).permutation(256)
    perm = src.net.fresh(s, 48).permutation(560)
    record = []
    for bias in range(2):
        suspect = (pool[np.argsort(~x[pool, 0], kind="stable")] if bias else pool)[:256]
        assert not len(np.intersect1d(suspect, left))
        inside = suspect[order[:64]]
        first = inside[:16]
        free = pool[~np.isin(pool, first)][perm]
        t = columns(x)
        pair = []
        for cap in (32, 64):
            answers = {}
            for mode in (
                range(5) if trace is None else np.roll(np.arange(5), s % 5).tolist()
            ):
                if trace is not None:
                    from time import perf_counter_ns

                    tick = perf_counter_ns()
                z, obs = select(t, x, y, first, free, clean, mode, cap)
                if trace is not None:
                    ok = y[z] != 0
                    pred = restore(t[z[ok]], y[z[ok]] != obs[ok], t[valid])
                    trace.append(
                        [bias, cap, mode, perf_counter_ns() - tick, len(z), len(pred)]
                    )
                answers[mode] = z, obs
            queries = [answers[i][0] for i in range(5)]
            assert all(
                len(np.unique(q)) == cap and not np.isin(q, left).any() for q in queries
            )
            assert all(len(np.unique(q)) == cap for q in queries)
            order2 = range(5)
            pred, stat = score(
                x,
                y,
                [answers[i][0] for i in order2],
                valid,
                [answers[i][1] for i in order2],
                suspect,
            )
            pair.append((pred, stat))
        record.append(pair)
    truth = y[valid] != clean[valid]
    out = []
    for bias, pair in enumerate(record):
        metrics = []
        for pred, stat in pair:
            assert pred.shape == (7, len(valid)) and np.all((pred >= 0) & (pred <= 1))
            metrics.append(
                [
                    stat,
                    np.square(pred - truth).sum(1).tolist(),
                    ((pred > 0.5) != truth).sum(1).tolist(),
                ]
            )
        out.append(
            [kind, level, bias, size, which, len(valid), int(truth.sum()), metrics]
        )
    return out


def batch(seed):
    return [
        r
        for i, j in enumerate((0, 6, 12, 18))
        for k in range(8)
        for r in device(seed + j + 100 * k, k, i)
    ]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
