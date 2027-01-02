"""R7713. Predict new decisions from old fitted interaction coefficients."""

import numpy as np
import rtm_repair_memofactor_data as old
import rtm_repair_memopolar_data as src
from rtm_repair_memodisplay_policy import gap
from rtm_repair_memodisplay_score import target

io, PINS = src.io, src.PINS
REG = "cd13f1ead76b34c670b29e162048e6faef6b3ed4"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memokernel-{label}.json"


DEST = file(7713, "policy")
METHODS = ("imitate", "train labels", "remove cross-channel", "refit same channel")
CHANNEL = np.tile(np.eye(3, dtype=bool), (2, 2)).ravel()


def features(signals):
    if signals.shape != (4, 1024, 2, 6) or not np.isfinite(signals).all():
        raise ValueError("Invalid input evidence")
    x = 0.5 * np.tanh(16 * signals.astype(np.float64))
    x[:, :, 1] *= 1 - 2 * src.ROWS[:, 4, None]
    return np.einsum("wtj,wtk->wtjk", x[:, :, 0], x[:, :, 1]).reshape(-1, 36)


def fit(x, y):
    return np.linalg.solve(x.T @ x + 0.1 * np.eye(x.shape[1]), x.T @ y)


def predict(train, test):
    x = features(train["signals"][:, 0])
    g = gap(train["logits"][:, :3])
    response = g[:, 0] - g[:, 1] - g[:, 2] + gap(train["off"])
    if response.shape != (4, 1024) or not np.isfinite(response).all():
        raise ValueError("Invalid old teacher response")
    y = np.stack([response.ravel(), target().ravel()], axis=1)
    w = np.zeros((4, 36))
    w[:2] = fit(x, y).T
    w[2] = w[0] * CHANNEL
    w[3, CHANNEL] = fit(x[:, CHANNEL], y[:, 0])
    margin = features(test["signals"]) @ w.T
    return w.reshape(4, 6, 6), margin.reshape(4, 1024, 4)


def policy(oldraw, raw):
    if len(oldraw) != 2 or len(raw) != 2:
        raise ValueError("Two backbones required")
    kernel, margin = map(
        np.stack,
        zip(*(predict(a, b) for a, b in zip(oldraw, raw, strict=True)), strict=True),
    )
    vote = np.where(abs(margin) <= 1e-12, 0, np.sign(margin)).astype(np.int8)
    return {"kernel": kernel, "margin": margin, "vote": vote}


def report():
    oldraw = [io.load(old.file(n, m), PINS[n]) for n, m in enumerate(old.MODELS, 7687)]
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7705)]
    return {
        "run": 7713,
        "registration": REG,
        "sources": [PINS[n] for n in (7687, 7688, 7705, 7706)],
        "methods": METHODS,
        "layout": "Backbone, estimator, left and right channel for kernels. Margins and votes have world, display and estimator after backbone.",
    }, policy(oldraw, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
