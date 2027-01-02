"""R7903. Lock predictions for inference-only masking and check both rebuilds."""

import numpy as np
import rtm_repair_memomasknum_data as src
from rtm_repair_memocalc_policy import paired, sign
from rtm_repair_memoprecise_policy import controls as full_controls

io, PINS = src.io, src.PINS
DEST = src.file(7903, "policy")
METHODS = (
    "masked internal",
    "internal",
    "transform",
    "previous",
    "masked external",
    "masked constant",
    "masked small",
    "masked wide",
    "external",
    "constant",
    "small",
    "wide",
    "disabled",
    "position",
    "masked ridge",
    "ridge",
    "old ridge",
    "simple check",
    "simple joint",
)


def controls(d):
    coef, old, rest = full_controls(d)
    x = d["testKey"].copy()
    x[..., 19:33] = 0
    masked = x.reshape(64, 2, 2, 2, 2, 171) @ coef
    np.testing.assert_allclose(masked[..., 0], -masked[..., 1], rtol=0, atol=1e-12)
    return coef, old, np.concatenate((masked[..., :1], rest), -1)


def validate(r):
    logits = r["logits"]
    if (
        logits.shape != (64, 2, 2, 2, 2, 14, 2)
        or r["live"].shape != (64, 2, 2, 2, 2, 2)
        or r["control"].shape != (2, 120, 4)
    ):
        raise ValueError("Invalid model outputs")
    if any(
        abs(r[k]).max() > 0.003
        for k in ("replayError", "liveError", "restoreError", "restoreCheckError")
    ) or not all(np.isfinite(y).all() for y in r.values()):
        raise ValueError("Replay discrepancy")
    p = r["params"]
    if (
        p.shape != (8,)
        or not (p[[1, 2, 4, 7]] == p[0]).all()
        or p.min() <= 0
        or not 0 <= p[0] - p[6] < 172
        or p[0] - p[5] != 304
        or r["relative"].max() > 0.025001
    ):
        raise ValueError("Changed parameter or write budget")
    np.testing.assert_allclose(r["gate"].sum(-1), 1, atol=2e-6, rtol=0)
    np.testing.assert_allclose(r["live"], logits[..., 0, :], atol=0.003, rtol=0)
    np.testing.assert_array_equal(r["gate"][..., 0, :], r["gate"][..., 1, :])
    np.testing.assert_array_equal(r["controlRows"], 2 * ((np.arange(120) * 37) % 512))
    m = paired(logits)
    np.testing.assert_array_equal(
        sign(m[..., 0]), sign(paired(r["live"][..., None, :])[..., 0])
    )
    clean = logits[..., 0, :].reshape(64, 2, 4, 2, 2)[:, :, [0, 3]]
    for key in ("restored", "restoredCheck"):
        fixed = r[key].reshape(clean.shape)
        np.testing.assert_allclose(fixed, clean, atol=0.003, rtol=0)
        np.testing.assert_array_equal(
            sign(paired(clean[..., None, :])), sign(paired(fixed[..., None, :]))
        )
    return m


def policy(d, raw):
    if len(raw) != 2:
        raise ValueError("Expected two models")
    coef, old, simple = controls(d)
    margins = np.stack([np.concatenate((validate(r), simple), -1) for r in raw])
    if not np.isfinite(margins).all():
        raise ValueError("Bad margins")
    vote = sign(margins)
    same = d["runs"][:, :2, 1] == d["runs"][:, :2, 2]
    for j in range(2):
        v = vote[:, :, j]
        np.testing.assert_array_equal(v[:, same[:, j], 0], v[:, same[:, j], 1])
        np.testing.assert_array_equal(
            v[:, same[:, 1 - j], :, 0], v[:, same[:, 1 - j], :, 1]
        )
    return {"margins": margins, "vote": vote, "coef": coef, "oldCoef": old}


def report():
    d = io.load(src.DEST, PINS[7900])
    r = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7901)]
    return {
        "run": 7903,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7900, 7901, 7902)],
        "methods": METHODS,
        "layout": "Model, tool, temporal order, earlier and check observed versions, readout. Positive chooses first answer.",
    }, policy(d, r)


if __name__ == "__main__":
    io.save(DEST, *report())
