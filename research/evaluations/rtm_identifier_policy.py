"""Value and purchase of a mapping check that leaves semantic uncertainty intact."""

from numbers import Integral

import numpy as np

ITEMS = 48
TIE_SEED = 585301


def _probabilities(value):
    a = np.asarray(value)
    if (
        a.shape[-1:] != (ITEMS,)
        or a.dtype.kind not in "fiu"
        or not ((a >= 0) & (a <= 1)).all()
    ):
        raise ValueError("Expected probabilities in rows of 48")
    return a.astype(float, copy=False)


def _scalar(value):
    a = np.asarray(value)
    if a.ndim or a.dtype.kind not in "fiu" or not np.isfinite(a):
        raise ValueError("Expected a finite real scalar")
    return float(a)


def plan(p, q=0.25, price=0.04, cap=12):
    """Rank questions using only the recorded mapping and a common flip probability.

    Order contains question indices from highest to lowest expected gross saving.
    A check identifies the mapping, so its gain is the variance of the two
    conditional probabilities p and 1-p, not the variance of the target bit.
    """
    p = _probabilities(p)
    q, price = _scalar(q), _scalar(price)
    if not 0 <= q <= 1 or price < 0:
        raise ValueError("Invalid flip probability or inspection price")
    if isinstance(cap, bool) or not isinstance(cap, Integral) or not 0 <= cap <= ITEMS:
        raise ValueError("Expected an integer cap between zero and 48")

    pre = q + (1 - 2 * q) * p
    # Compute |2p-1| on the same side of 0.5 even for complemented records.
    strength = 2 * np.maximum(p, 1 - p) - 1
    gain = q * (1 - q) * strength**2
    key = np.round(gain, decimals=14)
    ties = np.random.default_rng(TIE_SEED).permutation(ITEMS)
    order = np.lexsort((np.broadcast_to(ties, p.shape), -key), axis=-1)
    mask = np.zeros(p.shape, dtype=bool)
    np.put_along_axis(mask, order[..., :cap], True, axis=-1)
    mask &= key > price
    return {"pre": pre, "gain": gain, "mask": mask, "order": order}


def update(p, pre, mask, reply):
    """Use 0 for a confirmed mapping, 1 for a reversal, and 2 for unobserved."""
    p = _probabilities(p)
    pre = _probabilities(pre)
    mask, reply = np.asarray(mask), np.asarray(reply)
    if (
        pre.shape != p.shape
        or mask.shape != p.shape
        or reply.shape != p.shape
        or mask.dtype != bool
        or not np.isin(reply[mask], (0, 1)).all()
        or not (reply[~mask] == 2).all()
    ):
        raise ValueError("A binary mapping reply is allowed only on purchased rows")
    out = pre.copy()
    out[mask] = np.where(reply[mask] == 0, p[mask], 1 - p[mask])
    return out
