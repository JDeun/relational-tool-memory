"""R7885. Freeze extended numeric predictions and check both rebuilds."""

import numpy as np
import rtm_repair_memoprecise_data as src
from rtm_repair_memocalc_policy import paired, sign
from rtm_repair_memopick_policy import controls as original

io, PINS = src.io, src.PINS
DEST = src.file(7885, "policy")
METHODS = (
    "internal",
    "position",
    "external",
    "direct",
    "constant",
    "previous",
    "wide",
    "transform",
    "disabled",
    "old projection",
    "remove position",
    "remove transform",
    "new projection",
    "expanded ridge",
    "old ridge",
    "simple check",
    "simple joint",
)


def controls(d):
    x = d["trainKey"].reshape(1024, 171)
    m = 4 * d["trainMass"]
    old, simple = original(
        {**d, "trainKey": d["trainKey"][..., :19], "testKey": d["testKey"][..., :19]}
    )
    w = np.sqrt(m.sum(-1))
    design = np.vstack((x * w[:, None], np.eye(171)))
    q, r = np.linalg.qr(design, mode="reduced")
    coef = np.linalg.solve(r, q[:1024].T @ ((m[:, 0] - m[:, 1]) / w))
    pred = d["testKey"].reshape(64, 2, 2, 2, 2, 171) @ coef
    np.testing.assert_allclose(pred[..., 0], -pred[..., 1], atol=1e-12, rtol=0)
    return coef, old, np.concatenate((pred[..., :1], simple), -1)


def validate(r):
    logits = r["logits"]
    if (
        logits.shape != (64, 2, 2, 2, 2, 13, 2)
        or r["live"].shape != (64, 2, 2, 2, 2, 2)
        or r["loss"].shape != (8, 80)
    ):
        raise ValueError("Invalid model outputs")
    if any(
        abs(r[k]).max() > 0.003
        for k in (
            "replayError",
            "trainError",
            "liveError",
            "restoreError",
            "restoreCheckError",
        )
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
    np.testing.assert_allclose(r["diagLive"], r["diagLogits"][:, 0], atol=0.003, rtol=0)
    np.testing.assert_array_equal(
        sign(paired(r["diagLogits"].reshape(18, 2, 13, 2))[..., 0]),
        sign(paired(r["diagLive"].reshape(18, 2, 1, 2))[..., 0]),
    )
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
    d = io.load(src.DEST, PINS[7882])
    r = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7883)]
    return {
        "run": 7885,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7882, 7883, 7884)],
        "methods": METHODS,
        "layout": "Model, tool, temporal order, earlier and check observed versions, readout. Positive chooses first answer.",
    }, policy(d, r)


if __name__ == "__main__":
    io.save(DEST, *report())
