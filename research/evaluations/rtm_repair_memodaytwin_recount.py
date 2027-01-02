"""Independently reconstruct the eleven twin-record readers in shuffled order."""

import numpy as np


def _live(ep):
    """Decode each account into a carrier high bit and a warehouse low bit."""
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
        raise ValueError("Invalid live receipts")
    live = np.empty((32, 4), dtype=np.int64)
    for account in range(32):
        response = np.flatnonzero(probe[account] != base[account])
        if len(response) != 1:
            raise ValueError("Expected one responding carrier channel")
        carrier = response[0]
        warehouse = 1 - carrier
        for j, row in enumerate(current[account]):
            c = int(row[carrier] != base[account, carrier])
            w = int(row[warehouse] != base[account, warehouse])
            live[account, j] = 2 * c + w
    if not np.all(np.sort(live, axis=1) == np.arange(4)):
        raise ValueError("Missing current state")
    return live


def confirm(public, ep, lock, raw, obs, pred, i):
    """Verify one backbone without access to the scoring targets or hidden errors."""
    swap, flags, offers, received = (
        np.asarray(public[k]) for k in ("swap", "flags", "offers", "received")
    )
    ids = np.arange(256)
    if (
        swap.shape != (256,)
        or swap.dtype.kind not in "iu"
        or not np.array_equal(np.sort(swap), ids)
        or np.any(swap == ids)
        or not np.array_equal(swap[swap], ids)
    ):
        raise ValueError("Invalid prompt partners")
    if (
        flags.shape != (2, 256, 32, 2)
        or flags.dtype.kind not in "iu"
        or not np.isin(flags, (0, 1)).all()
        or offers.shape != flags.shape
        or offers.dtype.kind not in "iu"
        or np.any((offers < 0) | (offers > 7))
        or np.any(offers[..., 0] == offers[..., 1])
        or received.shape != (2, 2, 256, 32)
        or received.dtype.kind not in "iu"
        or obs.shape != received.shape
        or obs.dtype.kind != "i"
    ):
        raise ValueError("Invalid twin receipts")
    dates = np.asarray(ep["dates"])
    if (
        dates.shape != (32, 2)
        or dates.dtype.kind not in "iu"
        or np.any((dates < 0) | (dates > 7))
        or np.any(dates[:, 0] == dates[:, 1])
        or pred.shape != (3, 11, 2, 256, 32, 4)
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

    live = _live(ep)
    # Each negative sign toggles one bit. An old standard delivery negates
    # both signs, so XOR with three applies its contribution to the pair.
    old = flags.astype(np.int64) @ np.array([2, 1])

    def code(record, day):
        promise, standard = np.moveaxis(offers[record], -1, 0)
        if not np.all((day == promise) | (day == standard)):
            raise ValueError("Archived day outside its candidate pair")
        historical = old[record] ^ (3 * (day == standard))
        return historical[..., None] ^ live

    a = code(0, received[:, 0])
    b = code(1, received[:, 1])
    ranked, random = (
        code(0, np.where(reply == -1, received[:, 0], reply)) for reply in obs
    )

    def combine(first):
        # A one-sign disagreement means precisely one record has equal
        # signs. B wins only when it is that record, otherwise A wins.
        use_b = ((first == 1) | (first == 2)) & ((b == 0) | (b == 3))
        return np.where(use_b, b, first)

    main = combine(ranked)
    variants = (main, combine(random), combine(a), ranked, a)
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
            err_msg=f"Twin model {i}, arm {arm}, seed {seed}",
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
