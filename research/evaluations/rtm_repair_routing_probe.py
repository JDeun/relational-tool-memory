"""R6465. Fit a question relevance projection before any test label is used."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "91d924a67c2b1006df912da1d884e6a7e20f2c41"
FIELDS = ("middle", "residual", "mlpInput")
MODELS = ("qwen", "gemma")
DEST = io.ROOT / "rtm-autoresearch-6465-prefix-repair-routing-probe.json"
RIDGE = 0.1


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(length, 1e-15)


def design(u, dev):
    basis = []
    for name in FIELDS:
        x = u[name].astype(float)
        if dev:
            focus, later = x[:384].reshape(96, 2, 2, -1).transpose(1, 0, 2, 3)
        else:
            focus = x[:96].reshape(48, 2, -1)
            later = x[144:240].reshape(48, 2, -1)
        delta = focus - later
        basis.extend([unit(delta.mean(1)), unit((delta[:, 0] - delta[:, 1]) / 2)])
    return unit(np.concatenate(basis, -1))


def fit(x, y):
    # The intercept is unpenalized. Solve the centered dual ridge system.
    a = x - x.mean(0)
    dual = np.linalg.solve(a @ a.T + RIDGE * np.eye(len(a)), y - y.mean())
    w = a.T @ dual
    return np.r_[w, y.mean() - x.mean(0) @ w]


def predict(x, coef):
    return x @ coef[:-1] + coef[-1]


def crossfit(x, y, family):
    pred = np.empty(len(y))
    for k in np.unique(family):
        test = family == k
        pred[test] = predict(x[test], fit(x[~test], y[~test]))
    return pred


def load(n, label):
    return io.load(
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json", PINS[n]
    )


def dev_design(j, name):
    a = load(6294 + j, "scope-" + name)
    b = load(6429 + j, "priority-" + name)
    return np.concatenate([design(a, True), design(b, False)])


def report():
    a = load(6394, "focus-data")
    b = load(6428, "priority-data")
    z = load(6448, "ordered-sample")
    family = np.r_[a["dev_family"], b["family"] + 1 + max(a["dev_family"])]
    np.testing.assert_array_equal(np.bincount(family), np.full(18, 8))
    y = 1.0 - 2 * z["labels"]
    result = {"family": family}
    for j, name in enumerate(MODELS):
        x = dev_design(j, name)
        result["train_" + name] = crossfit(x, y, family)
        result["coef_" + name] = fit(x, y)
    return {
        "run": 6465,
        "registration": REG,
        "sources": [PINS[k] for k in (6294, 6295, 6394, 6428, 6429, 6430, 6448)],
        "fields": FIELDS,
        "ridge": RIDGE,
        "layout": "Per model 144 out-of-tool training predictions and one linear projection plus intercept fitted with all 144 development requests. No evaluation requests.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
