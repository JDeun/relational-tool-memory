"""R2006. Fit a full 8-by-8 interaction ridge control within training folds only."""

from time import perf_counter

import numpy as np
import rtm_carry_delivery_replay_policy as train
import torch

PATH = train.source.PATH.with_name("rtm-autoresearch-2006-replay-ridge.npz")
GRID = 10.0 ** np.arange(0, -7, -1)


def features(x):
    a, b = x[:, 0], x[:, 1]
    assert a.shape == b.shape == (len(x), 8)
    return np.column_stack(
        [np.ones(len(x)), a, b, (a[:, :, None] * b[:, None, :]).reshape(-1, 64)]
    )


def sufficient(x, p, y, w):
    label, delta = train.prior.target(
        torch.from_numpy(p), torch.from_numpy(y[:, None, :])
    )
    mass = delta.numpy() * w[None, :, None, None]
    ix = mass > 0
    u = features(x[ix])
    v = u.T * mass[ix]
    return v @ u, v @ label.numpy()[ix]


def fit(gram, rhs, lam):
    q = gram[0, 0]
    assert q > 0 and lam > 0
    a = gram / q + lam * np.diag([0.0] + [1.0] * (len(gram) - 1))
    b = rhs / q
    w = np.linalg.solve(a, b)
    np.testing.assert_allclose(a @ w, b, rtol=0, atol=1e-11)
    return w


def predict(x, p, weights):
    active = p[..., 1:] != p[..., :1]
    s = np.zeros((len(weights), *active.shape))
    s[:, active] = np.asarray(weights) @ features(x[active]).T
    act = train.prior.choose(torch.from_numpy(p), torch.from_numpy(s)).numpy()
    assert np.isfinite(s).all()
    return s, act


def arm(name):
    x, p, y, w, test, q, _ = train.inputs(name)
    with np.load(train.data.PATH, allow_pickle=False) as f:
        truth = f["y"]
    x, p, y, w, test, q = (a.numpy() for a in (x, p, y, w, test, q))
    folds = np.arange(128) // 32
    stats = [
        sufficient(x[folds == i], p[folds == i], y[folds == i], w) for i in range(4)
    ]
    gram, rhs = map(np.stack, zip(*stats, strict=True))
    validation = []
    for i in range(4):
        included = np.arange(4) != i
        params = [fit(gram[included].sum(0), rhs[included].sum(0), v) for v in GRID]
        ix = folds == i
        _, sel = predict(x[ix], p[ix], params)
        pred = np.take_along_axis(p[ix][None], sel[..., None], axis=-1)[..., 0]
        risk = (pred - truth[ix][None, :, None, :]) ** 2
        validation.append(np.einsum("ahit,i->a", risk, w, optimize=True) / (32 * 64))
    costs = np.stack(validation)
    best = costs.mean(0).argmin()
    coef = fit(gram.sum(0), rhs.sum(0), GRID[best])
    scores, choices = predict(test, q, [coef])
    return costs, GRID[best], coef, scores[0], choices[0].astype(np.uint8)


def prepare():
    values = []
    for name in train.ARMS:
        start = perf_counter()
        values.append(arm(name))
        print(name, values[-1][1], perf_counter() - start, flush=True)
    cols = ("cost", "lambda", "weight", "scores", "choice")
    doc = {k: np.stack(a) for k, a in zip(cols, zip(*values, strict=True), strict=True)}
    doc.update(
        grid=GRID,
        arms=np.array(train.ARMS),
        source=np.array(train.LOCK),
        other=np.array(train.prior.LOCK),
    )
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    train.data.data.save(PATH, prepare())
