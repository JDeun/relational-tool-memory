"""R6852. Fix the purchase and both contingent forecasts before querying any probe."""

import numpy as np
import rtm_repair_dualcheck_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6852, "policy")
TOL = 1e-12


def learn(history, hazard=1 / 12):
    if (
        history.ndim < 1
        or history.shape[-1] != 24
        or history.dtype.kind not in "iu"
        or not np.isin(history, np.arange(4)).all()
        or not 0 <= hazard <= 1
    ):
        raise ValueError("Invalid transition sample")
    series = history.reshape(-1, 24)
    n = len(series)
    # The final component always represents an unobserved new regime.
    weight = np.ones((n, 1))
    counts = np.full((n, 25, 4), 0.5)
    onehot = np.eye(4)[series]
    for i in range(24):
        c = counts[:, : i + 1]
        prob = c / c.sum(-1, keepdims=True)
        likelihood = np.take_along_axis(prob, series[:, i, None, None], axis=-1)[..., 0]
        posterior = weight * likelihood
        posterior /= posterior.sum(1, keepdims=True)
        c += onehot[:, i, None]
        weight = np.column_stack(((1 - hazard) * posterior, np.full(n, hazard)))
    learned = counts / counts.sum(-1, keepdims=True)
    p = (weight[..., None] * learned).sum(1)
    m = p.reshape(n, 2, 2)
    product = (m.sum(2, keepdims=True) * m.sum(1, keepdims=True)).reshape(n, 4)
    joint = np.stack((p, learned[:, 0], learned[:, 20], product), axis=1)
    np.testing.assert_allclose(joint.sum(-1), 1, atol=1e-12, rtol=0)
    return joint.reshape(*history.shape[:-1], 4, 4), weight.reshape(
        *history.shape[:-1], 25
    )


def choose(dist, probability, ticket):
    if (
        dist.shape != (2, 4, 24, 64, 4, 4)
        or probability.shape != (2, 6, 48)
        or ticket.shape != (48,)
        or ticket.dtype.kind not in "iu"
        or not np.array_equal(np.sort(ticket), np.repeat(np.arange(24), 2))
        or not np.isfinite(dist).all()
        or dist.min() < 0
        or not np.isfinite(probability).all()
        or probability.min() < 0
        or probability.max() > 1
    ):
        raise ValueError("Invalid distributions or request keys")
    np.testing.assert_allclose(dist.sum(-1), 1, rtol=0, atol=1e-12)
    q = dist[..., 0, :].reshape(2, 4, 24, 64, 2, 2)
    skip = np.stack(
        [np.diff(q.sum(axis=axis), axis=-1)[..., 0] > TOL for axis in (-1, -2)], axis=-1
    ).astype(np.uint8)
    # Each entry of loss is the joint mass of errors over both possible replies.
    select = np.empty((2, 4, 2, 6, 5, 48, 64), np.uint8)
    other = np.empty((*select.shape, 2), np.uint8)
    p = probability[..., None]
    importance = 0.2 + 0.6 * p
    for k, method in enumerate((0, 1, 2, 3, 0)):
        row = dist[:, :, ticket, :, method, :].reshape(2, 4, 1, 1, 48, 64, 2, 2)
        rev = row.swapaxes(-1, -2)
        loss0 = (1 - importance) * row.min(-1).sum(-1)
        loss1 = importance * rev.min(-1).sum(-1)
        take = loss1 < loss0 - TOL if k != 4 else p < 0.5 - TOL
        select[:, :, :, :, k] = take
        other[:, :, :, :, k] = np.where(
            take[..., None],
            rev[..., 1] > rev[..., 0] + TOL,
            row[..., 1] > row[..., 0] + TOL,
        )
    return {"select": select, "other": other, "skip": skip}


def report():
    a = io.load(src.DEST, PINS[6851])
    prob = io.load(src.prior.file(6847, "policy"), PINS[6847])["probability"]
    dist, weight = learn(a["history"])
    return {
        "run": 6852,
        "registration": REG,
        "sources": [PINS[n] for n in (6847, 6851)],
        "models": src.MODELS,
        "readers": src.READERS,
        "methods": src.METHODS,
        "scenarios": src.SCENARIOS,
        "layout": "Joint distribution by panel, regime, pair, path, estimator, transition. Forecast weights over segment starts. Purchased axis by panel, regime, model, reader, method, ticket, path. Other adds reply XOR 0 or 1. Skip by panel, regime, pair, path, axis. No probe response used.",
    }, {
        "probability": prob,
        "dist": dist,
        "weight": weight,
        **choose(dist, prob, a["ticketPair"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
