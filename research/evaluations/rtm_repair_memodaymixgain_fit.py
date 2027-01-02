"""R9598. Train a graded single-pass gate on historical panels only."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayselectgain_data as panel
from rtm_prefix_locks import PINS
from rtm_repair_memodayclausegate_data import decisions
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaymixgain_certificate import check
from rtm_repair_memodayreflect_linear import predict

REG = "95388afea4596474d056b7d74b0f8463902d67e2"
NAMES = ("fit", "policy", "score", "verify")
ARMS = (
    "graded",
    *panel.ARMS[1:3],
    "gradedX",
    "gradedZ",
    "gradedAvgX",
    "gradedAvgZ",
    "gradedPost",
    *panel.ARMS[8:23],
    "gradedFixed",
    "binary",
    "contrast",
)


def file(n, label):
    if n not in range(9598, 9602) or label != NAMES[n - 9598]:
        raise ValueError("Unexpected graded selector stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymixgain-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9598]), PINS[n])


def features(x, reader, margin, hint):
    u, v = [predict(row, reader, "avgX") for row in x]
    return np.stack(
        (
            margin.reshape(64, 4),
            np.abs(u - v),
            -u * v,
            hint.reshape(64, 4),
            hint.reshape(64, 4) == 0,
        ),
        -1,
    )


def fit(x, y):
    """Newton updates for penalized logistic regression with a free intercept."""
    if (
        x.ndim != 2
        or x.shape != (len(y), 5)
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
        or not 0 < y.mean() < 1
    ):
        raise ValueError("Expected two classes and five valid features")
    loc = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-9] = 1
    a = np.column_stack(((x - loc) / sd, np.ones(len(x))))
    theta = np.zeros(6)
    penalty = np.diag([10.0] * 5 + [0.0])
    for _ in range(50):
        p = np.exp(-np.logaddexp(0.0, -a @ theta))
        g = a.T @ (p - y) + penalty @ theta
        if np.max(np.abs(g)) < 1e-10:
            return loc, sd, theta[:-1], theta[-1]
        h = (a.T * (p * (1 - p))) @ a + penalty
        theta -= np.linalg.solve(h, g)
    raise ValueError("Did not reach stationarity")


def train(x, y):
    rows = [
        fit(x[i, :, lang::2].reshape(-1, 5), y[:, lang::2].ravel())
        for i, lang in np.ndindex(2, 2)
    ]
    out = {
        key: np.stack(part).reshape((2, 2) + np.shape(part[0]))
        for key, part in zip(
            ("loc", "sd", "w", "bias"), zip(*rows, strict=True), strict=True
        )
    }
    out["gradient"] = check(x, y, out)
    return out


def report():
    base = panel.pair.read(9486)
    plain = panel.read(9590)["oof"][:, 1]
    sources = [9486, 9590]
    features_by_panel = []
    y = []
    for k, (mod, n, raw) in enumerate(panel.TRAIN):
        sources.extend((n, raw, raw + 1))
        data = mod.read(n)
        hint = decisions(data)
        labels = panel.focus.labels(data["index"])
        y.append(labels[..., 0] != labels[..., 1])
        features_by_panel.append(
            np.stack(
                [
                    features(mod.read(raw + i)["x"], heads(base, i), plain[i, k], hint)
                    for i in range(2)
                ]
            )
        )
    return {
        "run": 9598,
        "registration": REG,
        "sources": [PINS[n] for n in sources],
        "layout": "Models and languages. Five features: held-out plain margin, absolute endpoint score difference, negative product, lexical cue, lexical tie. Sum logistic loss plus five times squared slope norm. No test inputs.",
    }, train(np.stack(features_by_panel, axis=1), np.stack(y))


if __name__ == "__main__":
    io.save(file(9598, "fit"), *report())
