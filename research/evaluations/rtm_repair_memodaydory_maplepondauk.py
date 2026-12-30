"""Keep the hidden signed joint distribution while deciding which way to probe."""

import json

import numpy as np
import rtm_repair_memodaydory_moorlandshrike as b
from rtm_repair_memodaydory_moorlandshrike import a, d, f, g, h, u, utility

SEEDS = range(258701001, 258701005)
ARMS = (*h.ARMS, "short", "projected")
I, J = np.triu_indices(12)


def features(x):
    linear = x.reshape(2, 12)
    return np.column_stack((np.ones(2), linear, linear[:, I] * linear[:, J]))


def hidden(state, signs, channel, external=False):
    mass = channel @ u.mode(state)
    if external:
        whole = np.array(
            [
                [u.step(state, ev, signs + [bit]).sum(0) for bit in (0, 1)]
                for ev in channel
            ]
        )
        return mass, whole[..., 1] - whole[..., 0], whole.sum(-1)
    post = (
        state[None] * channel[:, None, None, None, :] / mass[:, None, None, None, None]
    )
    z = b.advance(post[..., 1] - post[..., 0], len(signs) + 1).sum(1)
    joint = b.advance(post.sum(-1), len(signs) + 1).sum(1)
    factors = np.array([1 - 2 * u.rates(signs + [i])[:, :, 0] for i in (0, 1)])
    return mass, z[:, None] * factors[None], joint[:, None]


def basis(state, signs, curve, channel, external=False):
    mass, signed, weights = hidden(state, signs, channel, external)
    mean = signed.sum((2, 3))
    projection = mean[:, :, None, None] * weights
    first = mass @ np.interp((1 + mean) * 0.5, utility.GRID, curve)
    return first[0] - first[1], np.stack(
        [mass @ features(v) for v in (signed, projection)]
    )


def teacher(state, signs, curve, channel):
    total, _ = b.predict(state, signs, curve, channel, min(3, 23 - len(signs)), False)
    return total[0] - total[1]


def samples_for_fit(samples, counts, curves):
    for i, trace in enumerate(samples):
        state = u.start()
        clean = (i // 2) % 2
        signs = []
        for board, s, _, mat, _, _, bit, x in trace[:22]:
            tables = g.menu(
                h.z.law(counts[board.flag]),
                board,
                s.scout.cell,
                int(x[2]),
                (1, 1, 1 - clean),
            )
            curve = curves[board.flag, clean]
            channel = tables[0].sum(2)
            first, X = basis(state, signs, curve, channel)
            target = teacher(state, signs, curve, channel)
            yield i // 8, first, X, target
            signs.append(bit)
            state = u.step(state, mat.sum(1), signs)


def ridge(rows):
    X = np.stack([row[2] for row in rows])
    targets = np.array([r[3] - r[1] for r in rows])
    assert X.shape[1:] == (2, 91)
    return np.stack(
        [
            np.linalg.solve(x.T @ x + 0.01 * np.eye(91), x.T @ targets)
            for x in X.transpose(1, 0, 2)
        ]
    )


def fit(seed):
    counts = u.m.train(seed, h.z.Clock)
    samples = d.b.training(seed, counts)
    curves = utility.table(samples, counts)
    rows = list(samples_for_fit(samples, counts, curves))
    assert len(rows) == 704
    return counts, curves, d.c.calibrate(samples), ridge(rows)


def index(delta, bits):
    return f.rank(np.array([0.5 * delta * (1 - 2 * s) for s in bits[:2]]))


def loss(delta, idx, bits):
    return max(0.0, -(1 - 2 * bits[idx]) * delta)


def compare_estimates(state, signs, curve, channel, coef, bits):
    first, X = basis(state, signs, curve, channel)
    pred = first + (X * coef).sum(1)
    ext, Y = basis(state, signs, curve, channel, True)
    ref = ext + np.diag(Y @ coef.T)
    assert np.max(np.abs(pred - ref)) < 1e-11
    assert all(index(v, bits) == index(w, bits) for v, w in zip(pred, ref, strict=True))
    return first, pred


def choose(state, signs, curve, tabs, bits, pool, coef, arm):
    n = len(signs)
    if n >= 22:
        choice = b.myopic(state, signs, curve, tabs, bits, pool)[0]
        return choice, {
            "jerror": 0,
            "perror": 0,
            "jloss": 0,
            "ploss": 0,
            "split": 0,
            "jwin": 0,
            "pwin": 0,
            "eligible": 0,
        }
    channel = tabs[0].sum(2)
    if arm == 2:
        return index(teacher(state, signs, curve, channel), bits), {}
    if arm == 1:
        first, X = basis(state, signs, curve, channel)
        return index(first + X[1] @ coef[1], bits), {}
    _, pred = compare_estimates(state, signs, curve, channel, coef, bits)
    joint, projected = [index(v, bits) for v in pred]
    correct = teacher(state, signs, curve, channel)
    exact = index(correct, bits)
    return joint, {
        "jerror": int(joint != exact),
        "perror": int(projected != exact),
        "jloss": round(1e9 * loss(correct, joint, bits)),
        "ploss": round(1e9 * loss(correct, projected, bits)),
        "split": int(projected != joint),
        "jwin": int(joint == exact and projected != exact),
        "pwin": int(joint != exact and projected == exact),
        "eligible": 1,
    }


def validate(seed, k, counts, curves, widths, coef):
    selectors = [
        lambda *args: choose(*args, coef, 0),
        lambda *args: choose(*args, coef, 2),
        lambda s, l, c, t, b, p: (b[:2].index(0), {}),
        lambda s, l, c, t, b, p: (b[:2].index(1), {}),
        b.myopic,
        lambda *args: choose(*args, coef, 1),
    ]
    traces = [h.collect(seed, 4, k, counts, curves, sel) for sel in selectors]
    return g.compare(
        h.sessions(traces, widths, ARMS[len(h.BASE) :]), ARMS, "analytic", seed, k
    )


def batch(seed):
    params = fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
