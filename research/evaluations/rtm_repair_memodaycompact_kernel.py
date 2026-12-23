"""Compile the exact R9412 posterior for a new eighth site into 1,024 bytes."""

import numpy as np

_BITS = 1 << np.arange(8)
_FLIPS = np.r_[0, _BITS[:7]]
_WEIGHTS = np.array([256, 256, 128, 128, 128, 128], np.int32)[:, None]
# Independent mass two per word. At each of the first seven sites exactly one
# XOR neighbor reverses its sign, so 14 + 3*(6-1) + 2 = 31. Site eight and
# the unqueried sites keep the full 14 + 3*7 = 35.
_OBSERVED = np.where(np.arange(256)[:, None] & _BITS, -1, 1).astype(np.int32)
_OBSERVED *= np.array([62] * 7 + [70], np.int32)


def compile_new(old, now, order, masks, *, use_set=False):
    """Index by little-endian change bits and return packed positive signs."""
    old, now, order, masks = map(np.asarray, (old, now, order, masks))
    if (
        old.shape != (32,)
        or now.shape != (32,)
        or order.shape != (8,)
        or order.dtype.kind not in "iu"
        or order.min() < 0
        or order.max() >= 32
        or (len(set(order.tolist())) if use_set else np.unique(order).size) != 8
        or masks.shape != (2, 32)
        or masks.dtype != np.bool_
        or not ((np.abs(old) == 1) & (np.abs(now) == 1)).all()
    ):
        raise ValueError(
            "Expected signed histories, eight distinct sites and two partitions"
        )

    # Integrate the 256 independent hypotheses, including unqueried sites.
    prior = np.where(old == now, old, 0).astype(np.int32)
    total = np.broadcast_to(70 * prior, (256, 32)).copy()
    total[:, order] = _OBSERVED * old[order]

    # Scatter the six remaining signed masses to their unaltered word and
    # seven possible one-bit changes. Coincident words add their weights.
    states = np.empty((6, 32), np.int32)
    states[0], states[1] = old, now
    states[2:4] = np.where(masks, now, old)
    states[4:6] = np.where(masks, old, now)
    words = (states[:, order] != old[order]) @ _BITS
    masses = states * _WEIGHTS
    factors = np.full((8, 32), 3, np.int32)
    factors[0] = 14
    # Of three causes that flip an observation, only a true change flips
    # the target. At that single site the factor is 3 - 2 = 1.
    factors[np.arange(1, 8), order[:7]] = 1
    np.add.at(total, words[:, None] ^ _FLIPS, masses[:, None, :] * factors)
    positive = (total > 0) | ((total == 0) & (old > 0))
    return np.packbits(positive, axis=-1, bitorder="little")
