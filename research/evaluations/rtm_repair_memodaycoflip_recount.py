"""Replay paired archive updates and date readers without hidden error labels."""

import numpy as np
from rtm_repair_memodaytwin_recount import _live


def _variants(public, obs, live):
    flags, offers, received = (
        np.asarray(public[k]) for k in ("flags", "offers", "received")
    )
    if (
        flags.shape != (2, 256, 32, 2)
        or flags.dtype.kind not in "iu"
        or not np.isin(flags, (0, 1)).all()
        or offers.shape != flags.shape
        or offers.dtype.kind not in "iu"
        or np.any((offers < 0) | (offers > 7))
        or np.any(offers[..., 0] == offers[..., 1])
        or received.shape != (4, 2, 256, 32)
        or received.dtype.kind not in "iu"
        or obs.shape != (2, 4, 256, 32)
        or obs.dtype.kind != "i"
    ):
        raise ValueError("Invalid paired receipts")
    old = flags.astype(np.int64) @ np.array([2, 1])

    def polarity(record, day):
        promise, standard = np.moveaxis(offers[record], -1, 0)
        if not np.all((day == promise) | (day == standard)):
            raise ValueError("Archived day outside its candidate pair")
        # A standard delivery reverses both bits of the archived state.
        return old[record] ^ (3 * (day == standard))

    a = polarity(0, received[:, 0])
    b = polarity(1, received[:, 1])
    # The live state toggles the same bits in both records, so it cancels
    # from the contradiction test. Count only the other accounts, before
    # applying any recheck, separately in each environment and notice.
    contradiction = (a ^ b) == 3
    permit = np.empty_like(contradiction)
    accounts = np.arange(32)
    for j in accounts:
        permit[..., j] = (
            np.count_nonzero(contradiction[..., accounts != j], axis=-1) <= 1
        )

    def combine(first, second):
        x = first[..., None] ^ live
        y = second[..., None] ^ live
        # Only a single-bit disagreement can turn unequal signs into equal
        # signs. Prefer B exactly when it alone has equal signs.
        use_b = ((x == 1) | (x == 2)) & ((y == 0) | (y == 3))
        return np.where(use_b, y, x)

    def update(reply, enabled):
        repaired = polarity(0, np.where(reply == -1, received[:, 0], reply))
        flip = enabled & (repaired != a)
        return combine(repaired, np.where(flip, 3 - b, b))

    return (
        update(obs[0], permit),
        update(obs[0], False),
        update(obs[1], permit),
        update(obs[0], True),
        combine(a, b),
    )


def confirm(public, ep, lock, raw, obs, pred, i):
    """Check eleven readers for one backbone in the displayed notice order."""
    ids = np.arange(256)
    swap = np.asarray(public["swap"])
    if (
        swap.shape != (256,)
        or swap.dtype.kind not in "iu"
        or not np.array_equal(np.sort(swap), ids)
        or np.any(swap == ids)
        or not np.array_equal(swap[swap], ids)
    ):
        raise ValueError("Invalid prompt partners")
    dates = np.asarray(ep["dates"])
    if (
        dates.shape != (32, 2)
        or dates.dtype.kind not in "iu"
        or np.any((dates < 0) | (dates > 7))
        or np.any(dates[:, 0] == dates[:, 1])
        or pred.shape != (3, 11, 4, 256, 32, 4)
        or pred.dtype.kind not in "iu"
        or i not in (0, 1)
    ):
        raise ValueError("Invalid date panel or model")
    for field, shape in (
        (lock["role"][i], (4, 256)),
        (raw["score"], (3, 256, 4)),
        (raw["direct"], (3, 256, 4)),
        (raw["values"], (3, 256, 8, 8)),
        (raw["off"], (256, 8)),
    ):
        if field.shape != shape or not np.isfinite(field).all():
            raise ValueError("Invalid reader table")

    variants = _variants(public, obs, _live(ep))
    main = variants[0]
    p = ids[:, None, None]
    partner = swap[p]
    transpose = np.array([0, 2, 1, 3])
    promise, standard = dates.T[:, :, None]
    writer = raw["values"].argmax(-1)

    def choose(table, index):
        margin = (table[p, index] + table[partner, transpose[index]]) / 2
        return np.where(margin >= 0, promise, standard)

    def check(arm, expected, seed=None):
        saved = pred[:, arm] if seed is None else pred[seed, arm]
        np.testing.assert_array_equal(
            saved,
            np.broadcast_to(expected, saved.shape),
            err_msg=f"Coflip model {i}, arm {arm}, seed {seed}",
        )

    for seed in range(3):
        for arm, index in enumerate(variants):
            day = choose(raw["score"][seed], index)
            check(arm, writer[seed, p, day], seed)
            if arm == 0:
                check(10, day, seed)
        check(5, choose(raw["direct"][seed], main), seed)
    carrier, warehouse = main // 2, main % 2
    for arm, role in ((6, 0), (7, 3)):
        use_carrier = lock["role"][i, role, :, None, None] >= 0
        source = np.where(use_carrier, carrier, warehouse)
        check(arm, np.where(source == 0, promise, standard))
    check(8, np.where(carrier == 0, promise, standard))
    check(9, raw["off"].argmax(-1)[p])
