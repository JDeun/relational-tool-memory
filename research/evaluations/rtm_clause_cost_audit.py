"""Recheck the four clause orders against independent dispatch counterfactuals."""

import numpy as np
import rtm_dispatch_verify as verify


def _codes(a, shape, limit):
    x = np.asarray(a)
    if (
        x.shape != shape
        or x.dtype.kind not in ("biu" if limit == 1 else "iu")
        or x.min() < 0
        or x.max() > limit
    ):
        raise ValueError("Invalid clause decision or outcome code")
    return x


def check(choice, bit, action, status, pair):
    """Validate every probe and repair, then reconstruct each situation's costs."""
    shape = (2, 9, 4, 96, 4)
    choice = _codes(choice, (*shape, 3), 3)
    bit = _codes(bit, (*shape, 4), 1)
    action = _codes(action, (*shape, 4), 3)
    status = _codes(status, (*shape, 4), 3)
    pair = np.asarray(pair)
    if (
        pair.shape != (2, 9, 3, 24)
        or pair.dtype.kind != "f"
        or not np.isfinite(pair).all()
    ):
        raise ValueError("Invalid per-world clause costs")

    bits, outcomes = verify.counterfactuals()
    probe, no, yes = np.moveaxis(choice, -1, 0)
    # Column zero of the recovery table contains record 1. All four word
    # orders of a single scenario must use that same target record.
    record = (np.arange(96) // 4)[None, None, None, :]
    charge = np.empty(status.shape, dtype=np.int64)
    for family, state in np.ndindex(4, 4):
        k = probe[..., family]
        observed = bits[family, k, state]
        selected = np.where(observed, yes[..., family], no[..., family])
        result = outcomes[family, state, selected, record]
        if not np.array_equal(bit[..., family, state], observed):
            raise ValueError("Probe bit mismatch")
        if not np.array_equal(action[..., family, state], selected):
            raise ValueError("Contingent action mismatch")
        if not np.array_equal(status[..., family, state], result):
            raise ValueError("Repair status mismatch")
        charge[..., family, state] = np.array([0, 100, 200, 65])[result] + 6 * (k != 0)

    # Pr(BA|mismatch)=(2*hits+1)/14 on aligned sender notices. Thus all
    # four state probabilities are exact integer percentages in every world.
    sign = np.array([1, -1, -1, 1])
    histories = np.array([0, 2, 4, 6])
    centered = 10 * histories - 30
    ba = 35 + np.array([1, -1, 0])[:, None, None] * centered[:, None] * sign
    weights = np.stack(
        (np.full_like(ba, 17), 70 - ba, ba, np.full_like(ba, 13)), axis=-1
    )
    # Sum in integer units across four histories, four orders and four tools.
    grouped = charge.reshape(2, 9, 4, 24, 4, 4, 4)
    total = np.einsum("mahnofs,whos->mawn", grouped, weights)
    expected = total / (4**3 * 100 * 100)
    error = float(np.max(np.abs(expected - pair)))
    if error > 1e-12:
        raise ValueError(f"Per-world situation cost error {error}")
    return error
