"""R7843. Lock paired predictions and inspect bounded live writes before scoring."""

import numpy as np
import rtm_repair_memopick_data as src
from rtm_repair_memocalc_policy import paired, sign

io, PINS = src.io, src.PINS
DEST = src.file(7843, "policy")
METHODS = (
    "adaptive",
    "external",
    "direct",
    "off",
    "static",
    "forced old",
    "forced check",
    "forced joint",
    "ridge",
    "simple check",
    "simple joint",
)


def controls(d):
    x = d["trainKey"].reshape(1024, 57)
    m = 4 * d["trainMass"]
    if m.shape != (1024, 2) or (m < 0).any() or abs(m.sum() - 1024) > 1e-9:
        raise ValueError("Invalid training probabilities")
    weights = m.sum(-1)
    coef = np.linalg.solve((x.T * weights) @ x + np.eye(57), x.T @ (m[:, 0] - m[:, 1]))
    k = d["testKey"]
    ridge = k.reshape(*k.shape[:-2], 57) @ coef
    where = d["support"][..., 1:, :, :].sum(-1) > 0
    simple = np.select(
        np.moveaxis(where, -1, 0),
        np.moveaxis(k[..., 1:, 10::3], -1, 0),
        default=k[..., 1:, :10] @ d["coef"],
    )
    scores = np.concatenate((ridge[..., None], simple), -1)
    np.testing.assert_allclose(
        scores[..., 0, :], -scores[..., 1, :], atol=1e-12, rtol=0
    )
    return coef, scores[..., 0, :]


def validate(r):
    logits = r["logits"]
    if (
        logits.shape != (64, 2, 2, 2, 2, 8, 2)
        or r["live"].shape != (64, 2, 2, 2, 2, 2)
        or r["gate"].shape != (64, 2, 2, 2, 2, 4, 3)
    ):
        raise ValueError("Invalid model outputs")
    if any(
        abs(r[k]).max() > 0.003
        for k in ("replayError", "trainError", "liveError", "restoreError")
    ) or not all(np.isfinite(y).all() for y in r.values()):
        raise ValueError("Replay discrepancy")
    if (
        r["params"][0] != r["params"][1]
        or r["params"].min() <= 0
        or r["relative"].max() > 0.025001
    ):
        raise ValueError("Changed adapter constraint")
    np.testing.assert_allclose(r["gate"].sum(-1), 1, atol=2e-6, rtol=0)
    np.testing.assert_allclose(
        r["gate"][..., 0, :, :], r["gate"][..., 1, :, :], atol=2e-6, rtol=0
    )
    np.testing.assert_allclose(r["live"], logits[..., 0, :], atol=0.003, rtol=0)
    m = paired(logits)
    np.testing.assert_array_equal(
        sign(m[..., 0]), sign(paired(r["live"][..., None, :])[..., 0])
    )
    clean = logits[..., 0, :].reshape(64, 2, 4, 2, 2)[:, :, [0, 3]]
    repaired = r["restored"].reshape(clean.shape)
    np.testing.assert_allclose(repaired, clean, atol=0.003, rtol=0)
    np.testing.assert_array_equal(
        sign(paired(clean[..., None, :])), sign(paired(repaired[..., None, :]))
    )
    return m


def policy(d, raw):
    if len(raw) != 2:
        raise ValueError("Expected two models")
    coef, simple = controls(d)
    margins = np.stack([np.concatenate((validate(r), simple), -1) for r in raw])
    if not np.isfinite(margins).all():
        raise ValueError("Missing predictions")
    vote = sign(margins)
    same = d["runs"][:, :, 1] == d["runs"][:, :, 2]
    np.testing.assert_array_equal(vote[:, same[:, 0], :, 0], vote[:, same[:, 0], :, 1])
    for j in range(2):
        mask = same[:, j + 1]
        np.testing.assert_array_equal(vote[:, mask, j, :, 0], vote[:, mask, j, :, 1])
    return {"margins": margins, "vote": vote, "coef": coef}


def report():
    d = io.load(src.DEST, PINS[7840])
    r = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7841)]
    return {
        "run": 7843,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7840, 7841, 7842)],
        "methods": METHODS,
        "layout": "Model, tool, probe, observed old and new versions, method. Positive sign chooses first option in canonical order.",
    }, policy(d, r)


if __name__ == "__main__":
    io.save(DEST, *report())
