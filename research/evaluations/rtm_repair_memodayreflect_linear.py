"""Per-language standardized ridge heads. Both signs together weigh one example."""

import numpy as np


def fit(x, y, name, copies=1):
    if (
        x.ndim != 3
        or x.shape[:2] != y.shape
        or x.shape[0] % 2
        or not np.isin(y, [-1, 1]).all()
    ):
        raise ValueError("Need aligned paired-language training reports")
    if copies not in (1, 2) or not np.isfinite(x).all():
        raise ValueError("Invalid ridge inputs")
    rows = []
    for lang in (0, 1):
        a = x[lang::2].reshape(-1, x.shape[-1]).astype(float)
        truth = y[lang::2].reshape(-1).astype(float)
        mu, sd = a.mean(0), a.std(0)
        sd[sd < 1e-9] = 1.0
        z = (a - mu) / sd
        b = truth.mean()
        alpha = 0.1 * a.shape[1] * copies
        w = z.T @ np.linalg.solve(z @ z.T + alpha * np.eye(len(z)), truth - b)
        if not np.isfinite(w).all() or not w @ w > 1e-16:
            raise ValueError("Missing separating direction")
        rows.append((mu, sd, w, b))
    return {
        name + "_" + k: np.stack(pair)
        for k, pair in zip(
            ("loc", "sd", "w", "bias"), zip(*rows, strict=True), strict=True
        )
    }


def predict(x, heads, name):
    loc, sd, w, b = [heads[name + "_" + k] for k in ("loc", "sd", "w", "bias")]
    lang = np.arange(len(x)) % 2
    z = (x.astype(float) - loc[lang, None]) / sd[lang, None]
    return (z * w[lang, None]).sum(-1) + b[lang, None]


def shift(x, heads):
    f = predict(x, heads, "axis")
    w, sd = heads["axis_w"], heads["axis_sd"]
    u = sd * w / (w * w).sum(1, keepdims=True)
    return -2 * f[..., None] * u[np.arange(len(x)) % 2, None]
