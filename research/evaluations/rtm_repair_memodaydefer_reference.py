"""Reconstruct the four R8719 baselines without saved decisions or timing data."""

import numpy as np
import rtm_repair_memodaydefer_data as data


def _truth(clean, orders, rule):
    """Identify the true subject in the unmodified calibration and current order."""
    account, column = divmod(orders, 4)
    probe = clean["newProbe"] != clean["base"]
    if not (probe.sum(axis=-1) == 1).all():
        raise ValueError("Ambiguous carrier calibration")
    carrier = probe.argmax(axis=-1)
    # The warehouse is the other channel. Even rules honor an unchanged
    # assignment and odd rules honor a changed one.
    channel = carrier[account] ^ (rule // 2)
    changed = (
        clean["current"][account, column, channel] != clean["base"][account, channel]
    )
    standard = changed != (rule % 2)
    return clean["dates"][account, standard.astype(int)]


def _read(raw, role, swap, signs, dates):
    """Rebuild seed-zero source margins and apply the original day writer."""
    logits = raw["logits"][0]
    values = raw["values"][0]
    for x, shape in ((logits, (256, 4, 2, 8)), (values, (256, 8, 8)), (role, (4, 256))):
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError("Incomplete reference logits or role scores")

    # Subtract the two source logits within each edit before differencing
    # edits, preserving the original floating point precision.
    contrast = logits[..., 0] - logits[..., 1]
    score = (contrast[..., 0] - contrast[..., 1]).reshape(256, 2, 2)
    ids = np.arange(256)
    c, w = (signs < 0).astype(int).transpose(2, 0, 1)
    margin = (score[ids, c, w] + score[swap, w, c]) / 2
    promise, standard = dates.transpose(2, 0, 1)
    source = np.where(margin < 0, standard, promise)
    internal = values[ids, source].argmax(axis=-1)

    def direct(preference):
        sign = np.where(preference < 0, signs[..., 1], signs[..., 0])
        return np.where(sign < 0, standard, promise)

    # The deferred reader is held to the eager result even on skipped rows.
    return np.stack((internal, internal, direct(role[3]), direct(role[0])))


def verify_reference(public, ep, signs):
    """Return (model, arm, pass, notice) predictions and (pass, notice) truth."""
    orders, signs = np.asarray(public["orders"]), np.asarray(signs)
    if (
        orders.shape != (4, 256)
        or orders.dtype != np.int64
        or orders.min() < 0
        or orders.max() > 127
        or signs.shape != (4, 256, 2)
        or not np.isin(signs, (-1, 1)).all()
    ):
        raise ValueError("Invalid order IDs or receipt signs")
    original = data.prior.read(8702)
    clean = data.prior.read(8703)
    for k in ("train", "test", "trainSwap"):
        np.testing.assert_array_equal(public[k], original[k], err_msg=k)
    for k in ("base", "newProbe", "current", "dates"):
        np.testing.assert_array_equal(ep[k], clean[k], err_msg=k)
    np.testing.assert_array_equal(ep["y"], clean["trainY"][:, 1])
    perm = data.prior.permutation()
    swap = original["swap"]
    np.testing.assert_array_equal(swap, np.argsort(perm)[perm ^ 2])
    target = _truth(clean, orders, perm % 4)

    role = data.prior.read(8706)["role"]
    dates = clean["dates"][orders // 4]
    rows = []
    for i, name in enumerate(data.MODELS):
        raw = data.prior.read(8704 + i)
        np.testing.assert_array_equal(ep[name + "_w"], raw["w"][0])
        np.testing.assert_array_equal(
            ep[name + "_writer"], clean[name + "_internal_v"][0]
        )
        rows.append(_read(raw, role[i], swap, signs, dates))
    return np.stack(rows), target
