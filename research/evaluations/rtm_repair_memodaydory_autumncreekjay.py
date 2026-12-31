"""Learn the value of switching readers using disjoint calibration services."""

import json

import numpy as np
import rtm_repair_memodaydory_orchidvaleauk as d
from rtm_repair_memodaydory_orchidvaleauk import a, f, rank

SEEDS = range(272301001, 272301009)


def gap(p):
    v = np.sort(p)
    return float(v[-1] - v[-2])


def second(p):
    i = rank(p)
    q = p.copy()
    q[i] = -1.0
    j = rank(q)
    q = p.copy()
    q[i], q[j] = p[j], p[i]
    q = 0.99999999 * q + 1.0e-8 * np.eye(4)[j]
    assert rank(q) == j
    return q


def signals(x, alt, base):
    i, j = rank(alt), rank(base)
    return np.r_[
        1.0,
        x[1:],
        gap(alt),
        gap(base),
        alt[i] - alt[j],
        base[j] - base[i],
        abs(alt - base).sum() / 2,
        alt[i],
        base[j],
    ]


def hits(i, y):
    # Sorted output is a Cartesian product of two pairs of UTC answers.
    return np.array([i // 2 == y // 2, i % 2 == y % 2, i == y], float)


def regress(features, labels):
    design = np.stack(features)
    target = np.stack(labels)
    return np.linalg.solve(
        design.T @ design + np.eye(design.shape[1]), design.T @ target
    )


def train(samples):
    fits = []
    for key in range(3):
        xs, ys = [], []
        for x, _, b, t, h, y in samples:
            choice = (b, t, second(h))[key]
            i, j = rank(choice), rank(h)
            if i != j:
                xs.append(signals(x, choice, h))
                ys.append(hits(i, rank(y)) - hits(j, rank(y)))
        fits.append((regress(xs, ys) if xs else np.zeros((13, 3)), len(xs)))
    return fits, d.train(samples)


def route(x, option, h, w, strict=False):
    if rank(option) == rank(h):
        return h
    diff = signals(x, option, h) @ w
    return option if (min(diff) if strict else diff[2]) > 1e-10 else h


def predict(post, info, model):
    (x, _, b, t, h), (_, outside, erase, rev) = d.views(post, info)
    fits, ws = model
    w, v, c = (p[0] for p in fits)
    ans = route(x, b, h, w)
    explicit = route(x, outside, h, w)
    return {
        "memory": ans,
        "direct": explicit,
        "analytic": h,
        "neural": b,
        "strict": route(x, b, h, w, True),
        "gap": b if gap(b) > gap(h) else h,
        "mean": (b + h) / 2,
        "table_fit": d.mix(x @ ws[2], t, h),
        "table_product": t,
        "table_gate": route(x, t, h, v),
        "runner_up": route(x, second(h), h, c),
        "erased": route(x, erase, h, w),
        "opposite": route(x, rev, h, w),
    }


def batch(seed, idx, weights, model):
    return d.batch(seed, idx, weights, model, predict)


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    samples = d.calibrate(seeds[0] + 40000, weights)
    assert len(samples) == 1536
    model = train(samples)
    n = [v[1] for v in model[0]]
    checkpoint = [w.tobytes() for w, _ in model[0]]
    reports = [batch(s, i, weights, model) for i, s in enumerate(seeds)]
    assert checkpoint == [w.tobytes() for w, _ in model[0]] and before == f.snapshot(
        weights
    )
    return {"version": a.version(), "batches": reports, "fit": n}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
