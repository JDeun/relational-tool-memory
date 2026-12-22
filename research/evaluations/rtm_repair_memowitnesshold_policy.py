"""R8005. Lock split memory writes and the matched expression-aware controls."""

import numpy as np
import rtm_repair_memowitness_policy as prior
import rtm_repair_memowitnesshold_data as src
from rtm_repair_memocalc_policy import sign

io, PINS = src.io, src.PINS
DEST = src.file(8005, "policy")
NAMES = (
    "split",
    "uniform",
    "whole",
    "reverse",
    "witness",
    "audit",
    "replace",
    "retain",
    "external",
    "constant",
    "wide",
    "statewide",
    "disabled",
    "ridge",
    "uniform ridge",
    "witness ridge",
    "audit ridge",
    "drop joint",
)
W = np.array([0.25, 0.5, 0.75])


def validate(d, z, prior):
    if z["bound"].max() > 0.025001 or z["replayError"].max() > 0.003:
        raise ValueError("Write or replay bound exceeded")
    if z["control"].shape != (2, 3, 3, 2, 120, 4) or not all(
        np.isfinite(v).all() for v in z.values()
    ):
        raise ValueError("Invalid trace")
    for k in ("params", *(k for k in prior if k.endswith("_weight"))):
        np.testing.assert_array_equal(z[k], prior[k])
    ep = z["endpoint"]
    rows = d["rows"]
    expected = z["step"][:, :, rows][..., 0, :]
    err = abs(expected - z["live"]).max(-1)
    back = abs(ep[0][:, rows][:, :, 0, 0] - z["restored"]).max(-1)
    np.testing.assert_array_equal(err, z["liveError"])
    np.testing.assert_array_equal(back, z["restoreError"])
    if max(err.max(), back.max()) > 0.003:
        raise ValueError("Live check failed")
    np.testing.assert_allclose(ep[0, :, :, 0], ep[1, :, :, 0], rtol=0, atol=0.0001)

    if (
        z["endpoint"].shape != (2, 3, 1024, 2, 9, 2)
        or z["step"].shape != (2, 3, 1024, 3, 9, 2)
        or z["other"].shape != (2, 3, 1024, 3, 3, 2)
    ):
        raise ValueError("Wrong readout layout")


def unpack(a):
    z = prior.pair(a)
    return z.reshape(2, 3, 64, 2, 2, 2, *z.shape[-2:]).transpose(1, 2, 3, 4, 5, 0, 6, 7)


def ridge_parts(d):
    # Operate at full precision with the previously frozen linear coefficients.
    keys = d["testKey"][..., 0, :, :]
    np.testing.assert_array_equal(keys, -d["testKey"][..., 1, :, :])
    beta = d["coef"].reshape(3, 57)
    coefs = np.column_stack((np.ones(3), 1 - 2 * d["profiles"])) @ beta
    parts = np.einsum("tohbsk,psk->ptohbs", keys, coefs.reshape(3, 3, 19))
    old = np.repeat(parts[..., None, :], 2, axis=-2)
    new = np.stack([np.flip(parts, axis=k) for k in (3, 4)], -2)
    witness = d["witness"]
    w = np.where(witness[..., None] == 0, W, (witness[..., None] > 0).astype(float))
    x, y = old.sum(-1)[..., None], new.sum(-1)[..., None]
    uniform = x * (1 - W) + y * W
    split = uniform + (w - W) * (new[..., 2] - old[..., 2])[..., None]
    return x, y, uniform, split


def combine(d, ep, step, other):
    x, y, uniform, split = ridge_parts(d)
    hard, audit = prior.decisions(d["witness"])[..., :2].transpose(6, 0, 1, 2, 3, 4, 5)
    old, new = ep[..., 0, :], ep[..., 1, :]
    b = old[..., [0] * 8 + [1, 2, 5, 6, 7] + [0] * 4 + [8]].copy()
    b[..., 13:17] = x
    base = b[..., 0, :]
    o, f = [np.broadcast_to(z[..., 0, None], split.shape) for z in (old, new)]
    changed = np.stack(
        (
            step[..., 0],
            other[..., 0],
            other[..., 1],
            other[..., 2],
            np.where(hard, f, o),
            np.where(audit, f, o),
            f,
            o,
            step[..., 1],
            step[..., 2],
            step[..., 5],
            step[..., 6],
            step[..., 7],
            split,
            uniform,
            np.where(hard, y, x),
            np.where(audit, y, x),
            step[..., 8],
        ),
        -1,
    )
    same = d["runs"][:, :2, 1] == d["runs"][:, :2, 2]
    for order, slot in np.ndindex(2, 2):
        mask = same[:, order ^ slot]
        view = changed[:, :, order]
        view[..., slot, :, :][:, mask] = base[:, :, order][:, mask, ..., None, :]
    return base, changed


def report():
    d = io.load(src.DEST, PINS[8002])
    rows = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(8003 + j, name), PINS[8003 + j])
        saved = io.load(src.base.baseline.file(7946 + j, name), PINS[7946 + j])
        validate(d, raw, saved)
        rows.append(
            combine(d, *(unpack(raw[k]) for k in ("endpoint", "step", "other")))
        )
    b, c = [np.stack(v) for v in zip(*rows, strict=True)]
    return {
        "run": 8005,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7946, 7947, 8002, 8003, 8004)],
        "methods": NAMES,
        "layout": "Model, profile, tool, order, versions, then rechecked slot and weight if version changed, then method. Same returns keep the initial prediction.",
    }, {
        "base": sign(b),
        "flip": sign(c),
        "baseMargin": b,
        "flipMargin": c,
        "weights": W,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
