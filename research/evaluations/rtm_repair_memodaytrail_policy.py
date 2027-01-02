"""R9021. Causal daily predictions and correction of the first reliability summary."""

import numpy as np
import rtm_repair_memodaytrail_data as data
from rtm_repair_memodaytrail_direct import filter_prior, posterior
from rtm_repair_memodaytrail_fit import counts, design, lag


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predict(h, a, y, k, params):
    x = design(h, a, y, k)
    uniform = posterior(h, a, y, np.full(3, 1 / 3))
    prior = filter_prior(k)
    markov = posterior(h, a, y, prior)
    return np.stack(
        [
            sigmoid(x @ params["adaptive"]),
            sigmoid(x[..., :2] @ params["adaptive"][:2]),
            sigmoid(x[..., :2] @ params["static"]),
            uniform.reshape(*k.shape, 64),
            markov.reshape(*k.shape, 64),
        ],
        axis=2,
    )


def freeze(h, a, y, params):
    k = counts(h, a, y)
    p = predict(h, a, y, k, params)
    # A single day cannot read its newly computed summary or any future one.
    for t in (1, 12, 24, h.shape[1]):
        if t > h.shape[1]:
            continue
        truncated = k[:, :t].copy()
        truncated[:, -1] = (truncated[:, -1] + 1) % 9
        pred = predict(h[:, :t], a[:, :t], y[:, :t], truncated, params)
        np.testing.assert_allclose(pred, p[:, :t], rtol=0, atol=1e-13)
    corrupt = k.copy()
    corrupt[:, 0] = np.where(k[:, 0] == 0, 8, 0)
    modified = predict(h, a, y, corrupt, params)
    np.testing.assert_array_equal(p[:, 0], modified[:, 0])
    np.testing.assert_array_equal(p[:, :, 1:4], modified[:, :, 1:4])
    corrupt[:, 0] = k[:, 0]
    np.testing.assert_array_equal(p, predict(h, a, y, corrupt, params))
    asked = (a[..., None] == np.arange(8)).any(-2).reshape(*k.shape, 64)
    return {
        "prob": p,
        "counts": k,
        "prior": filter_prior(k),
        "state": lag(k),
        "asked": asked,
        "drift": np.abs(p - modified).mean((0, 3)),
        "flips": ((p > 0.5 + 1e-12) != (modified > 0.5 + 1e-12)).sum((0, 3)),
    }


def report():
    obs = data.read(9019)
    return {
        "run": 9021,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9019, 9020)],
        "arms": data.ARMS,
        "layout": "Held-out stream, step, rule, policy. Lagged state prior to each step, diagnostic mask, response to corrupted first summary and exact restoration. No regime schedule, seeds, training reports or scoring labels passed to freeze.",
    }, freeze(obs["h"], obs["actions"], obs["y"], data.read(9020))


if __name__ == "__main__":
    data.io.save(data.file(9021, "policy"), *report())
