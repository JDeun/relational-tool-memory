"""R7774. Freeze predictions for transformation evidence."""

import numpy as np
import rtm_repair_memoeditmap_data as src
import rtm_repair_memopolar_data as old
import rtm_repair_memoselective_policy as prior
from rtm_repair_memodisplay_policy import gap

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7774, "policy")
CONTROLS = ("old", "symbol", "numeric")
METHODS = (
    *prior.METHODS,
    *(
        f"{mode} {name}"
        for mode in ("internal", "imitate", "train labels", "product")
        for name in CONTROLS
    ),
    "direct ridge",
)


def variants(r, kernel):
    x = r["contextSignal"].astype(float)
    y = r["contextLogits"]
    delta = r["editLogit"]
    if (
        x.shape != (4, 3, 1024, 2, 3)
        or y.shape != (4, 3, 4, 1024, 2)
        or delta.shape != (4, 1024, 2, 2)
        or not all(np.isfinite(a).all() for a in (x, y, delta))
    ):
        raise ValueError("Invalid intervention trace")
    expected = x[:, 0] + 0.08 * np.clip(delta.sum(-1, keepdims=True), -1, 1)
    np.testing.assert_allclose(expected, r["signals"][..., 3:], atol=2e-7, rtol=2e-6)
    for k in range(2):
        np.testing.assert_allclose(
            x[:, 0] + 0.08 * np.clip(delta[..., k, None], -1, 1),
            x[:, k + 1],
            atol=2e-7,
            rtol=2e-6,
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


def direct(d):
    x = d["edit"]
    w = d["coef"]
    if (
        x.shape != (64, 2, 2, 10)
        or w.shape != (10,)
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Broken transformation evidence")
    item, _, left, right, rev = src.ROWS.T
    s = np.clip(x @ w, -1, 1)
    values = np.stack(
        [
            np.stack(
                [s[item, 0, l] * (1 - 2 * left), s[item, 1, r] * (1 - 2 * right)], -1
            )
            for l, r in src.WORLDS
        ]
    )
    return values, values.prod(-1) * (1 - 2 * rev)


def policy(d, weights, oldraw, raw, earlier):
    if not np.array_equal(d["inject"], src.INJECT):
        raise ValueError("Unexpected general intervention selection")
    for r in raw:
        np.testing.assert_array_equal(r["editCoef"], d["coef"].astype(np.float32))
    result = prior.policy(d, weights, oldraw, raw)
    np.testing.assert_array_equal(result["kernel"], earlier["kernel"])
    extra = np.stack(
        [variants(r, k) for r, k in zip(raw, earlier["kernel"], strict=True)]
    )
    scalar, pred = direct(d)
    for r in raw:
        np.testing.assert_allclose(
            np.clip(r["editLogit"].sum(-1), -1, 1), scalar, atol=3e-6, rtol=0
        )
    extra = np.concatenate(
        [extra, np.broadcast_to(pred[None, ..., None], (2, 4, 1024, 1))], -1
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
    d = io.load(src.DEST, PINS[7771])
    weights = [
        io.load(src.base.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7672)
    ]
    oldraw = [io.load(old.file(n, m), PINS[n]) for n, m in enumerate(old.MODELS, 7705)]
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7772)]
    earlier = io.load(prior.DEST, PINS[7722])
    return {
        "run": 7774,
        "registration": REG,
        "sources": [PINS[n] for n in (7672, 7673, 7705, 7706, 7722, 7771, 7772, 7773)],
        "methods": METHODS,
        "layout": "Backbone, world, one display, readout. The R7722 kernels stay fixed while the additive evidence changes. Direct regression uses the original float64 features.",
    }, policy(d, weights, oldraw, raw, earlier)


if __name__ == "__main__":
    io.save(DEST, *report())
