"""R9020. Fit signed diagnostic and relation logits with a lagged reliability state."""

import numpy as np
import rtm_repair_memodaytrail_data as data
from rtm_repair_memodaypriority_fit import features


def counts(h, a, y):
    relative = np.take_along_axis(h, a, axis=-1) * y
    return (np.abs(relative.sum(-1)) == 3).sum(-1)


def lag(k):
    state = np.zeros(k.shape, dtype=np.float64)
    for t in range(1, k.shape[1]):
        state[:, t] = 0.8 * state[:, t - 1] + 0.2 * (k[:, t - 1] / 8 - 0.25)
    return state


def design(h, a, y, k):
    vote = np.zeros_like(h, dtype=np.float64)
    np.put_along_axis(vote, a, y, axis=-1)
    raw = features(h, vote).reshape(*k.shape, 64, 2)
    return np.concatenate([raw, raw * lag(k)[..., None, None]], axis=-1)


def fit(x, source):
    params = np.zeros(x.shape[-1])
    x = x.reshape(-1, len(params))
    y = source.ravel()
    for _ in range(20):
        prob = 1 / (1 + np.exp(-(x @ params)))
        grad = x.T @ (prob - y) / len(x) + 1e-6 * params
        hessian = (x.T * (prob * (1 - prob))) @ x / len(x) + 1e-6 * np.eye(len(params))
        params -= np.linalg.solve(hessian, grad)
    return params


def report():
    train = data.read(9019)
    h, a, y, source = (train["train_" + k] for k in ("h", "actions", "y", "source"))
    x = design(h, a, y, counts(h, a, y))
    return {
        "run": 9020,
        "registration": data.REG,
        "sources": [data.PINS[9019]],
        "layout": "Coefficients v, u, mv, mu. Independently trained static two-feature model. No evaluation labels, seeds or rate schedule.",
    }, {"adaptive": fit(x, source), "static": fit(x[..., :2], source)}


if __name__ == "__main__":
    data.io.save(data.file(9020, "fit"), *report())
