"""R7807. Single-presentation margins. Only the last column reads both displays."""

import numpy as np
import rtm_repair_memofield_data as src
from rtm_repair_memointent_policy import sign

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7807, "policy")
NAMES = (
    "restore",
    "off",
    "language mean",
    "direct margin",
    "direct label",
    "direct common",
    "h only",
    "skip only",
    "mispaired",
    "two displays",
)


def gap(x):
    return x[..., 0].astype(float) - x[..., 1].astype(float)


def decisions(r):
    prior = gap(r["trainBase"])
    current = gap(r["testBase"])
    w = r["kernel"]
    if (
        w.shape != (512, 512)
        or prior.shape != (512,)
        or current.shape != (512,)
        or not all(np.isfinite(v).all() for v in r.values())
    ):
        raise ValueError("Unexpected trace")
    if max(r["repeatError"].max(), r["replayError"].max()) > 0.003:
        raise ValueError("Changed backbone")
    np.testing.assert_allclose(w.sum(1), 0, atol=1e-8, rtol=0)
    g = prior.reshape(64, 2, 2, 2)
    centered = current - g.mean((0, 2, 3))[np.arange(512) // 4 % 2]
    common = g.mean(3, keepdims=True).repeat(2, axis=3).ravel()
    projected = w @ (prior - common)
    target = np.tile([1.0, -1.0, -1.0, 1.0], 128)
    direct = current - common.mean() - w @ (common - common.mean())
    a, h, s, bad = ((current[:, None] - gap(r["replaced"])) / 2).T
    both = current - current.reshape(256, 2).mean(1).repeat(2)
    return np.stack(
        [a, current, centered, projected, w @ target, direct, h, s, bad, both], -1
    ).reshape(64, 2, 2, 2, 10)


def policy(raw):
    if len(raw) != 2:
        raise ValueError("Need two models")
    m = np.stack([decisions(r) for r in raw])
    return {"margins": m, "vote": sign(m)}


def report():
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7805)]
    return {
        "run": 7807,
        "registration": REG,
        "sources": [PINS[7805], PINS[7806]],
        "methods": NAMES,
        "layout": "Model, tool, language, request, presentation, method. Positive means first displayed record. Two-display diagnostic alone uses the opposite test display.",
    }, policy(raw)


if __name__ == "__main__":
    io.save(DEST, *report())
