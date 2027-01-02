"""Independently replay R8671 from the private state ledger and archived days."""

import numpy as np
import rtm_repair_memodayepisode_data as data


def _correction(ep, rule):
    flags = ep["histFlags"]
    dates = ep["histDates"]
    day = ep["histDay"]
    if (
        flags.shape != (256, 32, 2)
        or dates.shape != flags.shape
        or day.shape != (256, 32)
        or not np.isin(flags, (0, 1)).all()
        or np.any(dates[..., 0] == dates[..., 1])
        or not np.isin(dates, np.arange(8)).all()
    ):
        raise ValueError("Invalid archived states or day pairs")
    carrier, warehouse = flags.transpose(2, 0, 1)
    keep = np.choose(
        rule[:, None],
        (carrier == 0, carrier == 1, warehouse == 0, warehouse == 1),
    )
    np.testing.assert_array_equal(
        day, np.where(keep, dates[..., 0], dates[..., 1]), err_msg="archived day"
    )
    standard = day == dates[..., 1]
    return 2 * (carrier ^ standard).astype(np.int64) + (warehouse ^ standard)


def restore(raw, locked, ep, hid, i):
    """Check every seed and reader, returning the two-bit archive correction."""
    rule = data.permutation() % 4
    correction = _correction(ep, rule)
    carrier, warehouse = hid["status"].transpose(2, 0, 1)
    code = 2 * carrier + warehouse
    stale = np.where(
        (hid["oldChannel"] == hid["newChannel"])[:, None],
        code,
        2 * warehouse + carrier,
    )
    normal = code ^ correction[..., None]
    old = stale ^ correction[..., None]
    dates = ep["dates"]
    accounts = np.arange(32)[:, None]
    pred = locked["prediction"][i]
    writer = raw["values"].argmax(-1)[:, :, None, :]

    def check(arm, expected):
        np.testing.assert_array_equal(
            pred[:, arm],
            np.broadcast_to(expected, (3, 256, 32, 4)),
            err_msg=data.ARMS[arm],
        )

    def read(scores, index=normal, *, write=False):
        z = np.take_along_axis(scores[:, :, None, :], index[None], axis=-1)
        day = dates[accounts, (z < 0).astype(int)]
        return np.take_along_axis(writer, day, axis=-1) if write else day

    score = raw["score"]
    check(0, read(score, write=True))
    check(1, read(raw["direct"]))
    for arm, coef in enumerate((*locked["hidden"][i], *locked["text"]), start=2):
        a, b = coef.T
        grid = np.column_stack((a + b, a - b, b - a, -a - b))
        check(arm, read(grid[None]))
    check(6, raw["off"].argmax(-1)[None, :, None, None])
    check(7, read(score))
    check(8, read(score, old, write=True))
    check(9, read(raw["previous"], code[None], write=True))
    check(10, read(score, 3 - normal, write=True))
    check(11, read(score, write=True))
    check(12, read(score))
    # The dictionary resolves every notice's subject. Check against the
    # canonical target without relying on the archive or the dictionary parser.
    standard = np.stack((carrier, 1 - carrier, warehouse, 1 - warehouse))
    check(13, dates[accounts, standard[rule]])
    return correction
