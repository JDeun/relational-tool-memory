"""R7825. Pre-score vote freeze on paired presentations with identical evidence."""

import numpy as np
import rtm_repair_memocalc_data as src
from rtm_repair_memointent_policy import sign

io, PINS = src.io, src.PINS
DEST = src.file(7825, "policy")
PATHS = (
    "internal",
    "external",
    "direct",
    "disabled",
    "individual",
    "relation",
    "old",
    "ridge",
    "simple",
)


def paired(x):
    gap = x[..., 0].astype(float) - x[..., 1].astype(float)
    return (gap[..., 0, :] - gap[..., 1, :]) / 2


def controls(d):
    x = d["trainKey"]
    y = 1.0 - 2 * d["trainTarget"]
    if x.shape != (480, 19) or y.shape != (480,):
        raise ValueError("Unexpected development data")
    beta = np.linalg.solve(x.T @ x + np.eye(19), x.T @ y)
    key = d["testKey"]
    old = key[..., :10] @ d["coef"]
    support = d["support"].sum(-1) > 0
    simple = np.select(
        np.moveaxis(support, -1, 0), np.moveaxis(key[..., 10::3], -1, 0), default=old
    )
    values = np.stack([old, key @ beta, simple], -1)
    np.testing.assert_allclose(
        values[..., 0, :], -values[..., 1, :], atol=1e-12, rtol=0
    )
    return beta, values[..., 0, :]


def policy(d, raw):
    if len(raw) != 2:
        raise ValueError("Two model traces required")
    beta, c = controls(d)
    margins = []
    for r in raw:
        if r["logits"].shape != (64, 2, 4, 2, 6, 2) or r["live"].shape != (
            64,
            2,
            4,
            2,
            2,
        ):
            raise ValueError("Bad model layout")
        for k in ["replayError", "trainError", "liveError", "restoreError"]:
            if not (np.isfinite(r[k]).all() and np.abs(r[k]).max() <= 0.003):
                raise ValueError("Inconsistent model replay")
        x = r["logits"]
        np.testing.assert_allclose(r["live"], x[..., 0, :], atol=0.003, rtol=0)
        restored = r["restored"].reshape(64, 2, 2, 2)
        np.testing.assert_allclose(restored, x[:, :, 2, :, 0, :], atol=0.003, rtol=0)
        m = paired(x)
        np.testing.assert_array_equal(
            sign(m[..., 0]), sign(paired(r["live"][..., None, :])[..., 0])
        )
        np.testing.assert_array_equal(
            sign(m[:, :, 2, 0]), sign(paired(restored[..., None, :])[..., 0])
        )
        margins.append(np.concatenate([m, c], -1))
    margins = np.stack(margins)
    if not np.isfinite(margins).all():
        raise ValueError("Invalid margin")
    vote = sign(margins)
    np.testing.assert_array_equal(vote[:, ::4, 0, 0], vote[:, ::4, 1, 0])
    np.testing.assert_array_equal(vote[:, ::4, :, 2], vote[:, ::4, :, 3])
    return {"vote": vote, "margins": margins, "coef": beta}


def report():
    d = io.load(src.DEST, PINS[7822])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7823)]
    return {
        "run": 7825,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7822, 7823, 7824)],
        "paths": PATHS,
        "layout": "Model, tool, actual observed implementation, H/P/J/F, method. Positive chooses the first option in canonical order.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
