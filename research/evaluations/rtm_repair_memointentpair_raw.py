"""R8148. Check order-corrected service selection and the 26 frozen actions."""

import numpy as np
from rtm_repair_memopairwrite_raw import actions as replay_base

_LAYOUT = (2, 32, 4, 2, 2)


def _selection(margin):
    # Axes are register, service pair, state, display order, request.
    first = margin[..., 0, :, :]
    reverse = margin[..., 1, :, :]
    u = (first[..., 13] - reverse[..., 13]) / 2
    r = (first[..., 9] - reverse[..., 9]) / 2
    extra = np.stack((u, r + 4 * u, r + 12 * u), axis=-1)
    both = np.stack((extra, -extra), axis=3)
    np.testing.assert_array_equal(margin[..., 14:], both, err_msg="extra directMargin")

    # Resolve exact ties using the corrected slot router, then query order
    # within that display. A zero in a blended margin can have a nonzero R.
    fallback = np.stack((r, -r), axis=3)[..., None]
    decision = np.where(both == 0, fallback, both)
    second = decision < 0
    second[..., 1, :] |= decision[..., 1, :] == 0
    return second.astype(np.int64)


def actions(x, keys, train, margin):
    """Verify one backbone's selector and direct margins before replaying quantities."""
    logits = x["amountLogits"]
    selected = x["selected"]
    if (
        logits.shape != (1024, 9, 8)
        or logits.dtype.kind != "f"
        or not np.isfinite(logits).all()
    ):
        raise ValueError("amountLogits")
    if (
        selected.shape != (1024,)
        or selected.dtype.kind not in "iu"
        or not np.isin(selected, (0, 1)).all()
    ):
        raise ValueError("selected")
    if (
        margin.shape != (*_LAYOUT, 17)
        or margin.dtype != np.float64
        or not np.isfinite(margin).all()
    ):
        raise ValueError("directMargin")

    base = replay_base(
        {**x, "amountLogits": logits[:, :8]}, keys, train, margin[..., :14]
    )
    choice = _selection(margin)
    np.testing.assert_array_equal(
        selected, choice[..., 0].reshape(-1), err_msg="selected"
    )

    # Direct rules apply the selected service's old-to-recent change to
    # the request's own past bit. Neural logits keep their original display.
    records = keys[512:, 4:].reshape(1024, 2, 2)
    flip = records[..., 0] != records[..., 1]
    chosen = np.take_along_axis(flip, choice.reshape(1024, 3), axis=1)
    direct = 6 + (chosen != keys[512:, :1])
    ninth = 6 + (logits[:, 8, 6] > logits[:, 8, 5])
    result = np.empty((*_LAYOUT, 26), dtype=np.int64)
    result[..., :8] = base[..., :8]
    result[..., 8] = ninth.reshape(_LAYOUT)
    result[..., 9:23] = base[..., 8:]
    result[..., 23:] = direct.reshape(*_LAYOUT, 3)
    return result
