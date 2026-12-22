"""R7756. Freeze predictions with the gate exposed to different query states."""

import numpy as np
import rtm_repair_memopolar_data as old
import rtm_repair_memoresidual_data as src
import rtm_repair_memoselective_policy as prior
from rtm_repair_memodisplay_policy import gap

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7756, "policy")
CONTROLS = ("static", "cross domain", "within domain")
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
    gain = r["gain"]
    if gain.shape != (4, 1024, 3) or not ((gain >= 0.5) & (gain <= 1.5)).all():
        raise ValueError("Invalid gains")
    np.testing.assert_array_equal(gain[1], 1.0)
    np.testing.assert_array_equal(gain[2], np.roll(gain[0], 512, axis=0))
    np.testing.assert_array_equal(
        gain[3], np.roll(gain[0].reshape(2, 512, 3), 64, axis=1).reshape(1024, 3)
    )
    np.testing.assert_allclose(
        x[:, 0] * gain[0, :, None], r["signals"][..., 3:], atol=2e-7, rtol=2e-6
    )
    np.testing.assert_allclose(
        x[:, :1] * gain[None, 1:, :, None], x, atol=2e-7, rtol=2e-6
    )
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
    for r in raw:
        if r["gainParameters"] != 4 * r["h"].shape[1]:
            raise ValueError("Residual size changed")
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
    d = io.load(src.DEST, PINS[7753])
    weights = [
        io.load(src.base.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7672)
    ]
    oldraw = [io.load(old.file(n, m), PINS[n]) for n, m in enumerate(old.MODELS, 7705)]
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7754)]
    earlier = io.load(prior.DEST, PINS[7722])
    return {
        "run": 7756,
        "registration": REG,
        "sources": [PINS[n] for n in (7672, 7673, 7705, 7706, 7722, 7753, 7754, 7755)],
        "methods": METHODS,
        "layout": "Backbone, world, one display, readout. The R7722 kernels stay fixed while the three learned gains are displaced separately from the features.",
    }, policy(d, weights, oldraw, raw, earlier)


if __name__ == "__main__":
    io.save(DEST, *report())
