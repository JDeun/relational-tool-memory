"""R9263. Fit an order-invariant disagreement predictor using only earlier training data."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaygainlimit_data as limit
from rtm_prefix_locks import PINS

REG = "91d10a8939ce310bcb5ddbd11f1163ed99c7ba0c"
NAMES = ("fit", "policy", "score", "verify")
MODES = ("hidden", "report", "original", "mean", "rank")


def file(n, label):
    if n not in range(9263, 9267) or label != NAMES[n - 9263]:
        raise ValueError("Unknown pair selector stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypairselect-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9263]), PINS[n])


def normalize(x):
    x = x.astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite pair feature")
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, length, out=np.zeros_like(x), where=length > 0)


def features(raw):
    first, second = raw["h"].astype(float)
    diff = np.stack((first - second, raw["a"].astype(float) - raw["b"].astype(float)))
    return normalize(
        np.stack((diff[:, ::2], diff[:, 1::2]), axis=1).reshape(2, 2, 128, -1)
    )


def fit(raw, labels):
    if labels.shape != (64, 4, 2) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary training targets")
    truth = 2 * (labels[..., 0] != labels[..., 1]).astype(float) - 1
    y = np.stack([truth[lang::2].ravel() for lang in range(2)])
    unit = features(raw)
    gram = np.square(unit @ unit.swapaxes(-1, -2))
    alpha = np.linalg.solve(
        gram + 0.1 * np.eye(128), np.broadcast_to(y[None, :, :, None], (2, 2, 128, 1))
    )[..., 0]
    return {"unit": unit, "alpha": alpha}


def report():
    gate = limit.center.prev.gate
    return {
        "run": 9263,
        "registration": REG,
        "sources": [PINS[n] for n in (9192, 9224)],
        "layout": "Per-language kernel ridge on the squared cosine of internal or report differences. Penalty 0.1. No assessment features or labels.",
    }, fit(gate.read(9224), gate.old.prev.read(9192)["labels"])


if __name__ == "__main__":
    io.save(file(9263, "fit"), *report())
