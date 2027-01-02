"""R8999. Learn two signed contributions from training groups only."""

import numpy as np
import rtm_repair_memodaypriority_data as data


def signals(history, actions, observed, t=3):
    if t not in range(4) or not np.all(np.diff(np.sort(actions, axis=-1), axis=-1) > 0):
        raise ValueError("Expected up to three distinct diagnostic probes")
    h = (history[..., 1] == history[..., 2]).astype(np.float64) * 2 - 1
    if np.any(h.sum(-1)):
        raise ValueError("Expected disputed source receipts")
    h = h[..., 0].reshape(*h.shape[:2], 8, 8)
    y = (observed[..., 1] == observed[..., 2]).astype(np.float64) * 2 - 1
    v = ((actions[None, ..., :t, None] == np.arange(8)) * y[..., :t, None]).sum(-2)
    return h, v


def features(h, v, mode="learned"):
    agreement = h * v
    others = agreement.sum(-1, keepdims=True) - agreement
    if mode == "rotated":
        others = np.roll(others, 1, axis=-2)
    elif mode == "off":
        others = np.zeros_like(others)
    elif mode != "learned":
        raise ValueError("Invalid mode")
    return np.stack([v, h * others], axis=-1)


def fit(x, y):
    x = x.reshape(-1, 2)
    y = y.reshape(-1)
    params = np.zeros(2)
    for _ in range(20):
        p = 1 / (1 + np.exp(-(x @ params)))
        grad = x.T @ (p - y) / len(x) + 1e-6 * params
        hessian = (x.T * (p * (1 - p))) @ x / len(x) + 1e-6 * np.eye(2)
        params -= np.linalg.solve(hessian, grad)
    return params


def report():
    obs = data.read(8998)
    x = features(
        *signals(*(obs["train_" + k] for k in ("history", "actions", "observed")))
    )
    params = fit(x, obs["train_source"])
    return {
        "run": 8999,
        "registration": data.REG,
        "sources": [data.PINS[8998]],
        "layout": "Regularized logistic likelihood of current source. Coefficients for direct vote and leave-one-out historical priority agreement.",
    }, {"params": params}


if __name__ == "__main__":
    data.io.save(data.file(8999, "fit"), *report())
