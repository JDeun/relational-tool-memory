"""R7996. Freeze shared-context alternatives before recheck outcomes are scored."""

import numpy as np
import rtm_repair_memofixedmix_data as src
import rtm_repair_memoparallel_direct as direct
from rtm_repair_memocalc_policy import sign

io, PINS = src.io, src.PINS
DEST = src.file(7996, "policy")
NAMES = (
    "mixed writes",
    "mixed logits",
    "mixed keys",
    "audit",
    "replace",
    "retain",
    "external",
    "constant",
    "wide keys",
    "wide logits",
    "state wide keys",
    "state wide logits",
    "disabled",
    "ridge",
    "drop joint",
)
W = np.array([0.25, 0.5, 0.75])


def pair(values):
    # slot, profile, 1024 rows, choice, path, two answers
    gap = values[..., 0].astype(float) - values[..., 1]
    return (gap[:, :, ::2] - gap[:, :, 1::2]) / 2


def contrasts(ep, step, feat, ridge):
    old, fresh = ep[:, :, :, 0], ep[:, :, :, 1]
    w = W[:, None]
    line = old[..., None, :] * (1 - w) + fresh[..., None, :] * w
    x, y = ridge[..., 0, None], ridge[..., 1, None]
    o = np.broadcast_to(old[..., 0, None], line.shape[:-1])
    f = np.broadcast_to(fresh[..., 0, None], o.shape)
    changed = np.stack(
        (
            step[..., 0],
            line[..., 0],
            feat[..., 0],
            np.where(W > 0.5, f, o),
            f,
            o,
            step[..., 1],
            step[..., 2],
            feat[..., 5],
            line[..., 5],
            feat[..., 6],
            line[..., 6],
            line[..., 7],
            x * (1 - W) + y * W,
            step[..., 3],
        ),
        -1,
    )
    base = old[..., [0, 0, 0, 0, 0, 0, 1, 2, 5, 5, 6, 6, 7, 0, 8]].copy()
    base[..., 13] = ridge[..., 0]
    return base, changed


def validate(d, z, prior):
    if z["bound"].max() > 0.025001 or z["replayError"].max() > 0.003:
        raise ValueError("Write or replay bound exceeded")
    if z["control"].shape != (2, 3, 3, 2, 120, 4) or not all(
        np.isfinite(v).all() for v in z.values()
    ):
        raise ValueError("Invalid trace")
    for k in (
        "testLength",
        "testTokens",
        "params",
        *(k for k in prior if k.endswith("_weight")),
    ):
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
    np.testing.assert_allclose(
        ep[0, :, :, 0, :8], prior["logits"].reshape(3, 1024, 8, 2), rtol=0, atol=0.003
    )
    np.testing.assert_allclose(
        ep[0, :, :, 0, 8],
        prior["dropLogits"].reshape(3, 1024, 3, 2)[:, :, 2],
        rtol=0,
        atol=0.003,
    )


def policy(d, z, prior):
    validate(d, z, prior)
    keys = d["testKey"].reshape(1024, 3, 19)
    r = []
    for profile in d["profiles"]:
        score = direct.predict(keys, np.broadcast_to(profile, (1024, 2)), d["coef"])
        r.append(score)
    score = np.stack(r)
    np.testing.assert_allclose(score[:, ::2], -score[:, 1::2], atol=1e-12, rtol=0)
    ridge = np.stack(
        [np.stack([score[:, ::2], score[:, idx[::2]]], -1) for idx in d["flip"]]
    )
    base, changed = contrasts(
        pair(z["endpoint"]), pair(z["step"]), pair(z["feature"]), ridge
    )
    b = base[0].reshape(3, 64, 2, 2, 2, 15)
    c = changed.reshape(2, 3, 64, 2, 2, 2, 3, 15).transpose(1, 2, 3, 4, 5, 0, 6, 7)
    same = d["runs"][:, :2, 1] == d["runs"][:, :2, 2]
    # An alias must not give access to the hidden version. For equal
    # returns keep the initial read regardless of the two audit counts.
    for order, slot in np.ndindex(2, 2):
        mask = same[:, order ^ slot]
        for a in (b, c):
            view = a[:, :, order]
            np.testing.assert_array_equal(
                sign(view[:, mask]).take(0, axis=2 + slot),
                sign(view[:, mask]).take(1, axis=2 + slot),
            )
        orig = b[:, :, order][:, mask]
        where = c[:, :, order]
        where[..., slot, :, :][:, mask] = orig[..., None, :]
    return b, c


def report():
    d = io.load(src.DEST, PINS[7993])
    rows = []
    for j, name in enumerate(src.MODELS):
        z = io.load(src.file(7994 + j, name), PINS[7994 + j])
        prior = io.load(src.original.file(7982 + j, name), PINS[7982 + j])
        rows.append(policy(d, z, prior))
    base, flip = (np.stack(q) for q in zip(*rows, strict=True))
    return {
        "run": 7996,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7982, 7983, 7993, 7994, 7995)],
        "methods": NAMES,
        "layout": "Model, trust, tool, order, old and recent versions, then slot and weight for flipped versions, then readout. Equal values always retain the original read.",
    }, {
        "base": sign(base),
        "flip": sign(flip),
        "baseMargin": base,
        "flipMargin": flip,
        "weights": W,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
