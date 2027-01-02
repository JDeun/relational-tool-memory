"""R5705. Enumerate two independent links and the shared change hypothesis."""

from itertools import product
from numbers import Integral

import numpy as np

_PEER, _TARGET, _SHARED = np.array(list(product((0, 1), repeat=3))).T
_CODES = np.eye(8)
_PRICE = 0.06
_ATOL = 1e-12
_SKIP = (-1, -1)


def _bits(values, shape):
    x = np.asarray(values)
    if x.shape != shape or x.dtype.kind not in "iu" or not ((x == 0) | (x == 1)).all():
        raise ValueError("Expected integer precedence bits of the specified shape")
    return x.astype(np.int64, copy=False)


def _branches(old, current, link):
    """Return prior and conditional predictive distributions for all six actions."""
    # A learned link can differ from the visible equality rule. Do not replace
    # either supplied distribution by the true link in the generated world.
    changed = not np.array_equal(old[0], current)
    mass = link[0, _PEER] * link[1, _TARGET]
    mass *= 0.5 if changed else (_SHARED == 0)
    mass /= mass.sum()
    shared = _SHARED[:, None] == 1
    moves = shared & (_TARGET[:, None] == np.arange(2))
    outcomes = np.where(moves[:, :, None], current, old[3:])
    labels = _CODES[outcomes @ [4, 2, 1]]
    before = np.einsum("w,wto->to", mass, labels)

    moves = shared & (_PEER[:, None] == np.arange(2))
    bits = np.where(moves[:, :, None], current, old[1:3])
    # Axes are world, peer, relation, reply. Each potential reply is derived
    # from that world's actual endpoint, not from the caller's observed bit.
    branches = (bits[..., None] == np.arange(2)) * mass[:, None, None, None]
    evidence = branches.sum(axis=0)
    joint = np.einsum("wpbr,wto->pbrto", branches, labels)
    denom = evidence[..., None, None]
    posterior = np.divide(joint, denom, out=np.zeros_like(joint), where=denom > 0)

    # The mean multiclass Brier risk is one minus the sum of squared class
    # probabilities averaged over both targets. A probe is paid once per pair.
    before_risk = 1 - (before**2).sum(axis=-1).mean()
    after_risk = 1 - (joint * posterior).sum(axis=(2, 4)).mean(axis=-1)
    return before, posterior, evidence, before_risk - after_risk


def audit(old, current, link, action, observed):
    """Validate the registered decision and return two [target, 4a+2b+c] laws.

    Rows of old are the reference, two check-only peers and two targets.
    Rows of link are independent probabilities of the linked peer and target.
    A skipped check requires both action=(-1, -1) and observed=-1.
    """
    old = _bits(old, (5, 3))
    current = _bits(current, (3,))
    link = np.asarray(link)
    if (
        link.shape != (2, 2)
        or link.dtype.kind != "f"
        or not ((link >= 0) & (link <= 1)).all()
        or np.any(np.abs(link.sum(axis=1) - 1) > _ATOL)
    ):
        raise ValueError("Expected two normalized link distributions")
    if (
        not isinstance(action, tuple)
        or len(action) != 2
        or any(
            not isinstance(value, Integral) or isinstance(value, bool)
            for value in (*action, observed)
        )
    ):
        raise ValueError("Expected an integer action pair and reply")
    if not np.array_equal(current, old[0]) and (old[1:] == current).all(axis=1).any():
        raise ValueError("A changed reference must have a new order")
    before, posterior, evidence, gain = _branches(old, current, link.astype(float))
    expected = _SKIP
    if gain.max() > _PRICE + _ATOL:
        peer = int(np.argmax(link[0]))
        pair = int(np.flatnonzero(old[1 + peer] != current)[0])
        expected = (peer, pair)
        if gain[expected] < gain.max() - _ATOL:
            raise ArithmeticError("Preferred check disagrees with enumerated risk")
    if action != expected:
        raise ValueError(f"Expected action {expected}, got {action}")
    if action == _SKIP:
        if observed != -1:
            raise ValueError("Unexpected observation on a skipped check")
        return before, before.copy()
    index = (*action, int(observed))
    if observed not in (0, 1) or evidence[index] <= 0:
        raise ValueError("Missing or impossible observation")
    return before, posterior[index].copy()
