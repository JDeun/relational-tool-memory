"""R8627. Freeze predictions from all source choices before scoring."""

import numpy as np
import rtm_repair_memodayteach_data as data
from rtm_repair_memodayprofile_verify import _integers
from rtm_repair_memodayteach_extra import design


def scores(raw, episodes, name):
    key = name + "_"
    x = design(raw["h"], raw["final"], episodes[key + "center"])
    ans = np.stack(
        [
            row @ episodes[key + "weight" + str(i)]
            + episodes[key + "bias" + str(i)][:, None, :]
            for i, row in enumerate(x)
        ]
    )
    if ans.shape != (3, 3, 256, 7) or not np.isfinite(ans).all():
        raise ValueError("Invalid single-view scores")
    np.testing.assert_allclose(ans[0, 0, :, :3].T, raw["student"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        np.tile(ans[0, 0, :, 3], (3, 1)), raw["hardStudent"], atol=1e-9, rtol=0
    )
    return ans


def decisions(raw, pairs, z):
    if z.shape != (3, 3, 256, 7) or not np.isfinite(z).all():
        raise ValueError("Invalid first-pass estimates")
    pairs = _integers(pairs, (32, 2), 8)
    if (pairs[:, 0] == pairs[:, 1]).any():
        raise ValueError("Ambiguous source")
    m = np.zeros((3, 22, 256))
    for i, key in (
        (0, "margin"),
        (1, "oldMargin"),
        (2, "hardMargin"),
        (16, "pairedMargin"),
        (17, "linear"),
    ):
        m[:, i] = raw[key]
    m[:, 3] = z[0, 0, :, :3].T
    m[:, 4] = z[0, 0, :, 3]
    m[:, 5] = z[0, 0, :, 4:].T
    for k, site, penalty in ((6, 0, 1), (7, 0, 2), (8, 1, 0), (9, 2, 0)):
        m[:, k] = z[site, penalty, :, :3].T
    for k, site, penalty in ((10, 1, 0), (18, 0, 1), (19, 2, 0), (20, 0, 2)):
        m[:, k] = z[site, penalty, :, 3]
    m[:, 14] = m[:, 0]
    m[:, 15] = m[:, 3]
    m[:, 21] = raw["logits"][:, 0, :, 0] - raw["logits"][:, 0, :, 1]
    if not np.isfinite(m).all():
        raise ValueError("Invalid model decision")
    pred = np.where(m[..., None] >= 0, pairs[:, 0], pairs[:, 1])
    written = raw["values"].argmax(-1)
    for col in (0, 1, 2, 15, 16, 21):
        pred[:, col] = np.take_along_axis(written, pred[:, col], axis=2)
    pred[:, 11] = raw["off"].argmax(-1)[:, None]
    personal = m[:, 0, :, None] >= 0
    pred[:, 12] = np.where(personal, pred[:, 11], pred[:, 0])
    pred[:, 13] = np.where(personal, pred[:, 0], pred[:, 11])
    return pred


def parity(raw, pred):
    order = _integers(raw["timedOrder"], (32, 8), 32)
    actual = _integers(raw["timedPred"], (32, 4, 8), 8)
    expect = (
        pred[0, list(data.TIMED)][:, np.arange(256), order.ravel()]
        .reshape(4, 32, 8)
        .transpose(1, 0, 2)
    )
    ids = raw["timedMask"]
    if ids.shape != actual.shape or ids.dtype != bool:
        raise ValueError("Unexpected second-view mask")
    return np.stack(
        (
            (actual != expect).sum((0, 2)),
            (ids != (np.arange(4)[None, :, None] == 3)).sum((0, 2)),
        )
    )


def report():
    episodes = data.read(8624)
    rows = []
    for j, name in enumerate(data.MODELS):
        raw = data.read(8625 + j)
        z = scores(raw, episodes, name)
        pred = decisions(raw, episodes["test"], z)
        rows.append((pred, z, parity(raw, pred)))
    return {
        "run": 8627,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8624, 8625, 8626)],
        "arms": data.ARMS,
        "timed": data.TIMED,
        "layout": "Predictions on all orders, first-only ridge outputs and measured response/mask disagreements.",
    }, {
        k: np.stack(v)
        for k, v in zip(
            ("prediction", "score", "mismatch"), zip(*rows, strict=True), strict=True
        )
    }


if __name__ == "__main__":
    data.io.save(data.file(8627, "policy"), *report())
