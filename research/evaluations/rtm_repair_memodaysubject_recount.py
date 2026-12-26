"""Replay all paired-subject readers independently in the displayed notice order."""

import numpy as np
import rtm_repair_memodaysubject_data as data


def _codes(ep, rule):
    """Read the live carrier channel from the probe, then verify the old SQL day."""
    base, probe, current = (np.asarray(ep[k]) for k in ("base", "newProbe", "current"))
    if (
        base.shape != (32, 2)
        or probe.shape != base.shape
        or current.shape != (32, 4, 2)
        or any(
            a.dtype.kind not in "iu" or np.any((a < 0) | (a > 7))
            for a in (base, probe, current)
        )
    ):
        raise ValueError("Invalid live channel readings")
    responds = probe != base
    if not np.all(responds.sum(axis=-1) == 1):
        raise ValueError("Expected a single carrier response")
    changed = current != base[:, None]
    weights = np.where(responds, 2, 1)
    live = (changed * weights[:, None]).sum(axis=-1, dtype=np.int64)
    if not np.all(np.sort(live, axis=-1) == np.arange(4)):
        raise ValueError("Expected all four live states for each account")

    flags, offers, day = (
        np.asarray(ep[k]) for k in ("histFlags", "histDates", "histDay")
    )
    if (
        flags.shape != (256, 32, 2)
        or offers.shape != flags.shape
        or day.shape != flags.shape[:2]
        or any(x.dtype.kind not in "iu" for x in (flags, offers, day))
        or not np.isin(flags, (0, 1)).all()
        or np.any((offers < 0) | (offers > 7))
        or np.any(offers[..., 0] == offers[..., 1])
        or np.asarray(ep["histCalls"]).item() != day.size
    ):
        raise ValueError("Invalid archive fields or query count")
    # A rule's high bit selects the attribute and its low bit specifies the
    # state for honoring the original promise. This does not use a reader.
    index = np.arange(256)
    keep = flags[index, :, rule // 2] == (rule % 2)[:, None]
    np.testing.assert_array_equal(
        day, np.where(keep, offers[..., 0], offers[..., 1]), err_msg="archived SQL day"
    )
    old = flags.astype(np.int64) @ np.array([2, 1])
    # Choosing standard instead of promise inverts both old-state bits.
    correction = old ^ (3 * (day == offers[..., 1]))
    return live, correction


def confirm(ep, public, lock, raw, i, config=data):
    """Check paired readers for one model and return the per-order archive XOR."""
    order = config.permutation()
    swap = np.asarray(public["swap"])
    if swap.shape != (256,) or swap.dtype.kind not in "iu":
        raise ValueError("Expected one integer partner per notice")
    np.testing.assert_array_equal(swap, np.argsort(order)[order ^ 2])
    live, correction = _codes(ep, order % 4)
    normal = live[None] ^ correction[..., None]
    dates = np.asarray(ep["dates"])
    if (
        dates.shape != (32, 2)
        or dates.dtype.kind not in "iu"
        or np.any((dates < 0) | (dates > 7))
        or np.any(dates[:, 0] == dates[:, 1])
    ):
        raise ValueError("Invalid current day pairs")
    saved = lock["prediction"][i]
    if saved.shape != (3, len(config.ARMS), 256, 32, 4) or saved.dtype.kind not in "iu":
        raise ValueError("Expected three seeds and complete integral date predictions")
    for field, shape in (
        (lock["hidden"][i], (2, 256, 2)),
        (lock["text"], (2, 256, 2)),
        (lock["role"][i], (4, 256)),
        (raw["score"], (3, 256, 4)),
        (raw["direct"], (3, 256, 4)),
        (raw["values"], (3, 256, 8, 8)),
        (raw["off"], (256, 8)),
    ):
        if field.shape != shape or not np.isfinite(field).all():
            raise ValueError("Incomplete or nonfinite reader table")
    writer = raw["values"].argmax(axis=-1)[:, :, None, :]
    accounts = np.arange(32)[:, None]

    def check(arm, expected):
        np.testing.assert_array_equal(
            saved[:, arm],
            np.broadcast_to(expected, (3, 256, 32, 4)),
            err_msg=config.ARMS[arm],
        )

    def paired(scores):
        # Exchange the carrier and warehouse axes of the partner's 2x2 table.
        twin = scores[:, swap].reshape(-1, 256, 2, 2).swapaxes(-2, -1)
        return (scores + twin.reshape(scores.shape)) / 2

    def read(table, code=normal, *, write=False):
        score = np.take_along_axis(table[:, :, None, :], code[None], axis=-1)
        chosen = dates[accounts, (score < 0).astype(int)]
        return np.take_along_axis(writer, chosen, axis=-1) if write else chosen

    internal = paired(raw["score"])
    check(0, read(internal, write=True))
    check(1, read(paired(raw["direct"])))
    for arm, coef in enumerate((*lock["hidden"][i], *lock["text"]), start=2):
        a, b = coef.T
        grid = np.column_stack((a + b, a - b, b - a, -a - b))
        check(arm, read(paired(grid[None])))
    check(6, raw["off"].argmax(axis=-1)[None, :, None, None])
    check(7, read(raw["score"], write=True))
    check(8, dates[accounts, normal // 2])
    check(9, read(internal, live[None], write=True))
    check(10, read(internal, normal ^ 3, write=True))
    check(11, read(internal, write=True))
    compiled = np.concatenate((internal[..., :2], -internal[..., 1::-1]), axis=-1)
    check(12, read(compiled))
    for arm, role in enumerate(lock["role"][i], start=13):
        standard = np.where(role[:, None, None] >= 0, normal // 2, normal % 2)
        check(arm, dates[accounts, standard])
    if config.ARMS[-1] == "previousSymmetric":
        check(17, read(paired(raw["previous"]), write=True))
    return correction
