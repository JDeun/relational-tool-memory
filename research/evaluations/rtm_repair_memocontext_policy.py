"""R7740. Freeze predictions with the gate exposed to different query states."""

import numpy as np
import rtm_repair_memocontext_data as src
import rtm_repair_memopolar_data as old
import rtm_repair_memoselective_policy as prior
from rtm_repair_memodisplay_policy import gap

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7740, "policy")
CONTROLS = ("unit", "prior mean", "other task")
METHODS = (
    *prior.METHODS,
    *(
        f"{mode} {name}"
        for mode in ("internal", "imitate", "train labels", "product")
        for name in CONTROLS
    ),
)


def variants(r, kernel):
    x = r["contextSignal"].astype(float)
    y = r["contextLogits"]
    delta = r["weightDifference"]
    if (
        x.shape != (4, 3, 1024, 2, 3)
        or y.shape != (4, 3, 4, 1024, 2)
        or delta.shape != (3, 1024, 2)
        or not all(np.isfinite(a).all() for a in (x, y, delta))
    ):
        raise ValueError("Invalid intervention trace")
    np.testing.assert_array_equal(x[:, 0], r["signals"][..., :3])
    for side in range(2):
        idx = np.arange(4) ^ (1 << side)
        np.testing.assert_array_equal(x[..., side, :], x[idx, ..., side, :])
    g = gap(y)
    signed = (g[:, :, 0] - g[:, :, 1] - g[:, :, 2] + g[:, :, 3]) / 4
    orientation = 1 - 2 * src.ROWS[:, 4]
    v = 0.5 * np.tanh(16 * x)
    design = (v[..., 0, :, None] * v[..., 1, None, :]).reshape(-1, 9)
    prediction = (design @ kernel.reshape(2, 9).T).reshape(4, 3, 1024, 2) * orientation[
        :, None
    ]
    product = x.sum(-1).prod(-1) * orientation
    return np.concatenate(
        [signed, prediction[..., 0], prediction[..., 1], product], 1
    ).transpose(0, 2, 1)


def policy(d, weights, oldraw, raw, earlier):
    if not np.array_equal(d["inject"], src.INJECT):
        raise ValueError("Unexpected general intervention selection")
    result = prior.policy(d, weights, oldraw, raw)
    np.testing.assert_array_equal(result["kernel"], earlier["kernel"])
    extra = np.stack(
        [variants(r, k) for r, k in zip(raw, earlier["kernel"], strict=True)]
    )
    result["margins"] = np.concatenate((result["margins"], extra), -1)
    result["vote"] = np.concatenate(
        (
            result["vote"],
            np.where(abs(extra) <= 1e-12, 0, np.sign(extra)).astype(np.int8),
        ),
        -1,
    )
    return result


def report():
    d = io.load(src.DEST, PINS[7737])
    weights = [
        io.load(src.base.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7672)
    ]
    oldraw = [io.load(old.file(n, m), PINS[n]) for n, m in enumerate(old.MODELS, 7705)]
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7738)]
    earlier = io.load(prior.DEST, PINS[7722])
    return {
        "run": 7740,
        "registration": REG,
        "sources": [PINS[n] for n in (7672, 7673, 7705, 7706, 7722, 7737, 7738, 7739)],
        "methods": METHODS,
        "layout": "Backbone, world, one display, readout. The R7722 kernels stay fixed while only the weighting context changes.",
    }, policy(d, weights, oldraw, raw, earlier)


if __name__ == "__main__":
    io.save(DEST, *report())
