"""R7716. Direct readouts using the exact three relation inputs of the signed write."""

import numpy as np
import rtm_repair_memopolar_data as src

io, PINS = src.io, src.PINS
REG = "294973b2d346c189fc8834763ab2eabba22b7098"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memochannel-{label}.json"


DEST = file(7716, "policy")
METHODS = (
    "sum product",
    "saturated sum product",
    "saturated dot",
    "dot",
    "strongest saturated product",
)


def policy(raw):
    if len(raw) != 2:
        raise ValueError("Expected two backbones")
    e = np.stack([r["signals"] for r in raw]).astype(np.float64)
    if e.shape != (2, 4, 1024, 2, 6) or not np.isfinite(e).all():
        raise ValueError("Malformed evidence")
    e = e[..., 3:]
    t = 0.5 * np.tanh(16 * e)
    peak = np.take_along_axis(t, abs(t).argmax(-1, keepdims=True), axis=-1)[..., 0]
    m = np.stack(
        [
            e.sum(-1).prod(-1),
            t.sum(-1).prod(-1),
            t.prod(-2).sum(-1),
            e.prod(-2).sum(-1),
            peak.prod(-1),
        ],
        axis=-1,
    )
    m *= 1 - 2 * src.ROWS[:, 4, None]
    if not np.isfinite(m).all():
        raise ValueError("Nonfinite margin")
    v = np.where(abs(m) <= 1e-12, 0, np.sign(m)).astype(np.int8)
    return {"margin": m, "vote": v}


def report():
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7705)]
    return {
        "run": 7716,
        "registration": REG,
        "sources": [PINS[7705], PINS[7706]],
        "methods": METHODS,
        "layout": "Retrospective. Frozen question-conditioned relation channels only, no additional fitting. Model, world, display and method.",
    }, policy(raw)


if __name__ == "__main__":
    io.save(DEST, *report())
