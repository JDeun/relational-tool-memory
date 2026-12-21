"""R6942. Decode two evidence bits and the requested side separately."""

import numpy as np
import rtm_repair_canary_data as src
import rtm_repair_canary_layer as layer
import rtm_repair_canary_policy as base
from rtm_repair_slotread_policy import vote

io, PINS = src.io, src.PINS
REG = "a3d25638cd207af18a2d6b753984761b36d3a3eb"
METHODS = (
    "decode",
    "off",
    "reverse",
    "explicit",
    "explicit_off",
    "give_u",
    "give_v",
    "explicit_all_off",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-readback-{label}.json"


DEST = file(6942, "policy")


def targets(side):
    if side.ndim != 1 or not np.isin(side, [0, 1]).all():
        raise ValueError("Missing requested sides")
    _, u, z = layer.rows(len(side)).T
    r = 1 - 2 * (np.repeat(side.astype(int), 16) ^ (np.arange(len(u)) // 8 % 2))
    return np.column_stack([u, u * z, r])


def fit(hidden, side):
    if hidden.ndim != 2 or len(hidden) != 768 or side.shape != (48,):
        raise ValueError("Invalid training panel")
    h = hidden.astype(float)
    center = h.mean(0)
    scale = np.linalg.norm(h - center) / np.sqrt(len(h))
    if not scale > 0 or not np.isfinite(scale):
        raise ValueError("Invalid scale")
    x = (h - center) / scale
    w = x.T @ np.linalg.solve(x @ x.T + 0.1 * np.eye(len(x)), targets(side))
    return center, np.asarray(scale), w


def combine(d, u, v, r, conditional):
    """Factor the conditional mean into an offset and a side contrast."""
    if (
        conditional.shape != (2, 2)
        or not np.isin(u, [-1, 0, 1]).all()
        or not np.isin(v, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid signs or means")
    z = u * v
    a, b = (conditional.mean(0) + z[:, None] * (conditional[1] - conditional[0]) / 2).T
    return (u * (a + b) + d * r.clip(-1, 1) * (a - b)) / 2


def predict(run, data):
    center, scale, w = fit(run["cueTrain"], data["train"])

    def decode(x):
        if x.shape != (1024, len(center)) or not np.isfinite(x).all():
            raise ValueError("Incomplete readback")
        return (x.astype(float) - center) / scale @ w

    bits = decode(run["cue"])
    off = decode(layer.expand(run["inside"]))
    blank = decode(layer.expand(run["direct"]))
    d, u, z = layer.rows(64).T

    def read(x, give_u=False, give_v=False):
        U = u if give_u else np.sign(x[:, 0])
        V = u * z if give_v else np.sign(x[:, 1])
        return base.unpack(combine(d, U, V, x[:, 2], data["mean"]))

    score = np.stack(
        [
            read(bits),
            read(off),
            read(bits[np.arange(len(bits)) ^ 1]),
            read(bits, True, True),
            read(off, True, True),
            read(bits, True),
            read(bits, False, True),
            read(blank, True, True),
        ]
    )
    return score, bits, (center, scale, w)


def report():
    data = io.load(src.DEST, PINS[6933])
    results = [
        predict(io.load(src.file(n, m), PINS[n]), data)
        for n, m in enumerate(src.MODELS, 6934)
    ]
    scores, decoded = (
        np.stack(items) for items in list(zip(*results, strict=True))[:2]
    )
    if scores.shape != (2, 8, 2, 2, 2, 64, 2) or not np.isfinite(scores).all():
        raise ValueError("Incomplete predictions")
    fitted = {
        m + key: v
        for m, (_, _, params) in zip(src.MODELS, results, strict=True)
        for key, v in zip(("Center", "Scale", "Weight"), params, strict=True)
    }
    return {
        "run": 6942,
        "registration": REG,
        "sources": [PINS[n] for n in (6933, 6934, 6935)],
        "methods": METHODS,
        "layout": "R6936 score axes. Decoded raw outputs in R6933 ticket-major order, last index is u, u*z and +1 for the first displayed operation. All methods share one fitted probe per model.",
    }, {"score": scores, "decoded": decoded, "choice": vote(scores), **fitted}


if __name__ == "__main__":
    io.save(DEST, *report())
