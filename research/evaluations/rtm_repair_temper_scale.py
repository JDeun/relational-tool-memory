"""R6476. Temper relevance using development-only out-of-tool predictions."""

import numpy as np
import rtm_repair_routing_probe as probe

io = probe.io
PINS = probe.PINS
REG = "f854a8c1d05cd80ee51458532663e7e45af5ea5b"


def file(n, tag):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-temper-{tag}.json"


DEST = file(6476, "scale")


def weight(x, y):
    x = x.clip(-3, 3)
    norm = x @ x
    alpha = np.clip((x @ y) / norm, 0.0, 1.0) if norm > 0 else 0.0
    loss = np.array([np.mean((w * x - y) ** 2) for w in (0.0, 1.0, alpha)])
    if loss[-1] > loss.min() + 1e-12:
        raise ArithmeticError("Invalid bounded optimum")
    return alpha, loss


def report():
    gate = io.load(probe.DEST, PINS[6465])
    y = 1.0 - 2 * probe.load(6466, "routing-sample")["labels"]
    a, loss = zip(*(weight(gate["train_" + m], y) for m in probe.MODELS), strict=True)
    return {
        "run": 6476,
        "registration": REG,
        "sources": [PINS[6465], PINS[6466]],
        "layout": "Per-model multiplier and development mean squared error for zero, unscaled, and scaled traces. Optimism expected for training error after calibration.",
    }, {"alpha": np.array(a), "loss": np.stack(loss)}


if __name__ == "__main__":
    io.save(DEST, *report())
