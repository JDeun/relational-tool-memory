"""R8695. Eight shuffled passes over fixed pairs of counterfactual notices."""

import numpy as np
from rtm_repair_memodayprofile_data import schedule

SEED = 869501


def design(swap):
    """Return delivery order, notice and stable slot at each pass and row.

    Slots follow the smaller member of each pair in ascending order. Draw the
    orientation bits, then two order permutations, redrawing only the second
    until each slot changes account. Draw eight row permutations and finally
    the four-arm schedule. Sort each pass by slot to recover ABBB, ABBB
    order IDs and four copies of each of the two partner notices.
    """
    partner = np.asarray(swap)
    ids = np.arange(256)
    if (
        partner.shape != ids.shape
        or partner.dtype != np.int64
        or ((partner < 0) | (partner >= 256) | (partner == ids)).any()
        or not np.array_equal(partner[partner], ids)
    ):
        raise ValueError("Expected a fixed-point-free int64 involution of 256 notices")

    rng = np.random.default_rng(SEED)
    lower = ids[ids < partner]
    first = np.where(rng.integers(2, size=128), partner[lower], lower)
    a = rng.permutation(128)
    b = rng.permutation(128)
    while np.any(a // 4 == b // 4):
        b = rng.permutation(128)

    slot = np.stack([rng.permutation(128) for _ in range(8)])
    notice = np.vstack((first[slot[:4]], partner[first][slot[4:]]))
    orders = b[slot]
    orders[::4] = a[slot[::4]]
    return {
        "notice": notice,
        "orders": orders,
        "slot": slot,
        "plan": schedule(rng, 128),
    }
