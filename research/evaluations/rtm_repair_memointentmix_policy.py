"""R7792. Fit a record selector only on the other domain."""

import numpy as np
import rtm_repair_memointent_data as src
import rtm_repair_memointent_policy as base

io, PINS = src.io, src.PINS
REG = "3ee27b67053052c6b93832aa1e97afff1388411b"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memointentmix-{label}.json"


DEST = file(7792, "policy")
COLUMNS = (
    (3, 4, 5, 6, 7, 0),
    (3, 4, 5, 6, 7, 1),
    (3, 4, 5, 6, 7),
    (3, 4, 5, 6, 7, 0, 1),
)
NAMES = ("positive mix", "off mix", "cosines", "both mix", "positive", "off")


def fit(x):
    if x.shape != (128, 11) or not np.isfinite(x).all():
        raise ValueError("Malformed training responses")
    scale = np.sqrt(np.mean(x * x, axis=0))
    scale[scale == 0] = 1
    a = np.tanh(x / scale)
    beta = np.zeros((11, 4))
    for j, cols in enumerate(COLUMNS):
        train = a[:, cols]
        beta[list(cols), j] = np.linalg.solve(
            train.T @ train + 4 * np.eye(len(cols)), train.T @ np.tile([1.0, -1.0], 64)
        )
    return scale, beta


def policy(x):
    v = x["margins"]
    if v.shape != (2, 64, 2, 2, 11) or not np.isfinite(v).all():
        raise ValueError("Invalid margins")
    by_domain = v.reshape(2, 2, 128, 11)
    scales = np.empty((2, 2, 11))
    weights = np.empty((2, 2, 11, 4))
    out = np.empty((2, 2, 128, 4))
    for model, domain in np.ndindex(2, 2):
        scale, beta = fit(by_domain[model, 1 - domain])
        scales[model, domain] = scale
        weights[model, domain] = beta
        out[model, domain] = np.tanh(by_domain[model, domain] / scale) @ beta
    margins = np.concatenate([out.reshape(2, 64, 2, 2, 4), v[..., :2]], -1)
    return {
        "margins": margins,
        "vote": base.sign(margins),
        "scales": scales,
        "weights": weights,
    }


def report():
    return {
        "run": 7792,
        "registration": REG,
        "sources": [PINS[7789]],
        "methods": NAMES,
        "layout": "Target domain indexes both scale and coefficient. Each is trained on the opposite domain. Model, item, language, independent request, reader.",
    }, policy(io.load(base.DEST, PINS[7789]))


if __name__ == "__main__":
    io.save(DEST, *report())
