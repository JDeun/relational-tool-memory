"""R5710. Independently enumerate the two links and the scope of a change."""

from itertools import product

import numpy as np

_COST = 0.06
_ATOL = 1e-12
_PEER, _TARGET, _SHARED = np.array(list(product((0, 1), repeat=3))).T
_MOVE = (_SHARED[:, None] == 1) & (_TARGET[:, None] == np.arange(2))
_CHANGE = (_SHARED[:, None] == 1) & (_PEER[:, None] == np.arange(2))

# Every distinguishing bit of a given peer has the same two possible
# partitions of the worlds: this peer kept or changed its order. For each
# branch accumulate its mass and the joint mass of each target changing.
_REPLIES = _CHANGE[:, :, None] == np.arange(2)
_BRANCHES = (
    np.concatenate(
        (_REPLIES[..., None], _REPLIES[..., None] & _MOVE[:, None, None, :]), axis=-1
    )
    .reshape(8, -1)
    .astype(float)
)


def _bits(values, shape):
    bits = np.asarray(values)
    if (
        bits.shape != shape
        or bits.dtype.kind not in "iu"
        or not ((bits == 0) | (bits == 1)).all()
    ):
        raise ValueError("Expected integer precedence bits of the specified shape")
    return bits


def _laws(link, changed):
    mass = link[:, 0, _PEER] * link[:, 1, _TARGET]
    mass *= 0.5 if changed else (_SHARED == 0)
    mass /= mass.sum(axis=1, keepdims=True)
    before = mass @ _MOVE
    branches = (mass @ _BRANCHES).reshape(-1, 2, 2, 3)
    denom = branches[..., :1]
    joint = branches[..., 1:]
    after = np.divide(joint, denom, out=np.zeros_like(joint), where=denom > 0)

    # Only two outcome labels have mass per target. Its categorical Brier
    # risk is 2*p*(1-p), averaged across the two targets before paying once.
    prior = (before * (1 - before)).sum(axis=-1)
    conditional = (after * (1 - after)).sum(axis=-1)
    gain = prior[:, None] - (denom[..., 0] * conditional).sum(axis=-1)
    return before, after, denom[..., 0], gain


def audit(old, current, link, action, observed):
    """Verify optimal probes and return each target's probability of changing.

    The old and current six-bit orders are shared across methods. Supply a
    single [2,2] link law, action pair and observed bit, or aligned batches
    [N,2,2], [N,2], [N]. Row zero of each law describes the sentinel pair.
    Use (-1,-1) and -1 for a skipped probe. An unchanged reference implies
    zero change probability, even if a target already matched the reference.
    """
    old = _bits(old, (5, 6))
    current = _bits(current, (6,))
    changed = not np.array_equal(old[0], current)
    if changed and (old[1:] == current).all(axis=1).any():
        raise ValueError("Changed reference must use a new order")

    link = np.asarray(link)
    action = np.asarray(action)
    observed = np.asarray(observed)
    single = link.ndim == 2
    if single:
        link, action, observed = link[None], action[None], observed[None]
    if (
        link.ndim != 3
        or link.shape[1:] != (2, 2)
        or not len(link)
        or link.dtype.kind != "f"
        or not ((link >= 0) & (link <= 1)).all()
        or np.any(np.abs(link.sum(axis=2) - 1) > _ATOL)
    ):
        raise ValueError("Expected two normalized link distributions per method")
    if (
        action.shape != (len(link), 2)
        or action.dtype.kind not in "iu"
        or observed.shape != (len(link),)
        or observed.dtype.kind not in "iu"
    ):
        raise ValueError("Expected integer action pairs and replies")

    before, posterior, evidence, gain = _laws(link.astype(float, copy=False), changed)
    # A bit shared with the old order always has zero information.
    differences = old[1:3] != current
    all_gain = gain[:, :, None] * differences
    best = all_gain.max(axis=(1, 2))
    call = best > _COST + _ATOL
    rows = np.flatnonzero(call)
    peer = link[rows, 0].argmax(axis=1)
    pair = differences.argmax(axis=1)[peer]
    if np.any(all_gain[rows, peer, pair] < best[rows] - _ATOL):
        raise ArithmeticError("Registered action disagrees with enumerated Brier gain")
    expected = np.full((len(link), 2), -1, dtype=int)
    expected[rows, 0], expected[rows, 1] = peer, pair
    wrong = np.flatnonzero((action != expected).any(axis=1))
    if len(wrong):
        i = wrong[0]
        raise ValueError(f"Method {i} expected action {expected[i]}, got {action[i]}")
    if (observed[~call] != -1).any() or not np.isin(observed[rows], (0, 1)).all():
        raise ValueError("Reply is missing, invalid or supplied without a check")
    reply = (observed[rows] == current[pair]).astype(int)
    if (evidence[rows, peer, reply] <= 0).any():
        raise ValueError("Impossible reply")
    after = before.copy()
    after[rows] = posterior[rows, peer, reply]
    return (before[0], after[0]) if single else (before, after)
