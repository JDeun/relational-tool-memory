"""R7780. Freeze individual action signs under fixed and zero references."""

import numpy as np
import rtm_repair_memofixedref_data as src
from rtm_repair_memoeditmap_policy import direct

io, PINS, REG, base = src.io, src.PINS, src.REG, src.base
DEST = src.file(7780, "policy")
NAMES = ("new", "old", "new sum", "old sum", "new mimic", "old mimic", "ridge", "zero")


def contrast(y):
    gap = y[..., 0].astype(float) - y[..., 1].astype(float)
    return (gap[..., 0, :] - gap[..., 1, :] - gap[..., 2, :] + gap[..., 3, :]) / 4


def mimic(e, k, anchor):
    t = 0.5 * np.tanh(16 * e)
    return np.stack([(t[:, :, 0] @ k) @ anchor, t[:, :, 1] @ (anchor @ k)], -1)


def reader(r, k, model, anchor, ridge):
    x = model["anchored"]
    z = model["neutral"]
    if (
        x.shape != (4, 2, 2, 4, 1024, 2)
        or z.shape != (4, 2, 4, 1024, 2)
        or not all(np.isfinite(a).all() for a in model.values())
    ):
        raise ValueError("Invalid fixed-reference replay")
    if max(model["replayError"].max(), model["offError"].max()) > 0.003:
        raise ValueError("Replay drift")
    np.testing.assert_allclose(
        anchor @ r["frozen_internal_direction"][3:].astype(float),
        model["reference"],
        atol=1e-6,
        rtol=1e-6,
    )
    one = contrast(x).transpose(0, 1, 3, 2)
    zero = contrast(z).transpose(0, 2, 1)
    np.testing.assert_array_equal(zero, 0)
    a = r["signals"][..., 3:].astype(float)
    b = r["contextSignal"][:, 0].astype(float)
    out = np.stack(
        [
            one[:, 0],
            one[:, 1],
            a.sum(-1),
            b.sum(-1),
            mimic(a, k, anchor),
            mimic(b, k, anchor),
            ridge,
            zero,
        ],
        -1,
    )
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite predictions")
    for side in [0, 1]:
        np.testing.assert_array_equal(
            out[:, :, side], out[np.arange(4) ^ (1 << side), :, side]
        )
    return out


def policy(d, raw, ref, anchor, models):
    np.testing.assert_array_equal(anchor, [0.25] * 3)
    ridge, _ = direct(d)
    if len(models) != 2:
        raise ValueError("Missing model")
    m = np.stack(
        [
            reader(r, k[0], v, anchor, ridge)
            for r, k, v in zip(raw, ref["kernel"], models, strict=True)
        ]
    )
    return {
        "margins": m,
        "vote": np.where(abs(m) <= 1e-12, 0, np.sign(m)).astype(np.int8),
    }


def report():
    d = io.load(base.DEST, PINS[7771])
    raw = [io.load(base.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7772)]
    ref = io.load(base.file(7774, "policy"), PINS[7774])
    anchor = io.load(src.DEST, PINS[7777])["anchor"]
    models = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7778)]
    return {
        "run": 7780,
        "registration": REG,
        "sources": [PINS[n] for n in (7771, 7772, 7773, 7774, 7777, 7778, 7779)],
        "methods": NAMES,
        "layout": "Backbone, world, display, side, reader. The prompt is unchanged. No final option reversal in either side score.",
    }, policy(d, raw, ref, anchor, models)


if __name__ == "__main__":
    io.save(DEST, *report())
