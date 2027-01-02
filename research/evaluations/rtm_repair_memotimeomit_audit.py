"""Replay the nearest-record omission rules from visible binary histories."""

import numpy as np

# State zero is the high bit. Precompute all 256 possible archive profiles.
_CODES = (0xF0, 0x0F, 0xCC, 0x33, 0xAA, 0x55, 0x66, 0x99)
_BITS = np.unpackbits(np.array(_CODES, np.uint8)[:, None], axis=1).astype(bool)
_COST = np.array([[(x ^ code).bit_count() for code in _CODES] for x in range(256)])
_NEAREST = _COST == _COST.min(axis=1, keepdims=True)


def audit(sim, observed, states):
    """Return the common probe, nearest multiplicity and four ordered actions."""
    sim, observed, states = map(np.asarray, (sim, observed, states))
    if (
        sim.ndim != 2
        or sim.shape[1] != 80
        or sim.dtype != np.float64
        or not np.isfinite(sim).all()
        or (np.abs(sim) > 1 + 1e-12).any()
    ):
        raise ValueError("Expected finite float64 cosines to 80 records")
    n = len(sim)
    if (
        observed.shape != (n, 80, 8)
        or observed.dtype.kind not in "iu"
        or not np.isin(observed, [0, 1]).all()
    ):
        raise ValueError("Expected eight binary integer observations per record")
    if (
        states.shape != (n, 8)
        or states.dtype.kind not in "iu"
        or (np.sort(states, axis=1) != np.arange(8)).any()
    ):
        raise ValueError("Expected permutations of states zero through seven")

    rows = np.arange(n)
    first = sim.argmax(axis=1)
    matches = _NEAREST[np.packbits(observed, axis=-1)[..., 0]]
    count = matches.sum(axis=-1)
    tie = count[rows, first]
    nearest = matches[rows, first]

    # Probe the state whose response is closest to balanced before any omission.
    weights = np.exp(16 * (sim - sim[rows, first, None]))
    votes = ((weights / count)[:, None] @ matches)[:, 0]
    probability = (votes @ _BITS) / votes.sum(axis=1, keepdims=True)
    gap = np.abs(probability - 0.5)
    choice = (gap <= gap.min(axis=1, keepdims=True) + 1e-12).argmax(axis=1)

    # The reply filters rules, without changing any record's original tie cost.
    support = np.where(matches, (sim - np.log(count) / 16)[..., None], -2.0)
    keep = support.max(axis=1)
    support[rows, first] = -2.0
    omit = support.max(axis=1)
    actions = np.empty((n, 2, 8, 4), dtype=bool)
    for reply in (0, 1):
        compatible = _BITS[:, choice].T == reply
        unique = (nearest & compatible).sum(axis=1) == 1
        included = np.where(compatible, keep, -np.inf).argmax(axis=1)
        excluded = np.where(compatible, omit, -np.inf).argmax(axis=1)
        winners = np.column_stack(
            (
                np.where(tie > 1, excluded, included),
                included,
                excluded,
                np.where(unique, included, excluded),
            )
        )
        actions[:, reply] = _BITS[winners[:, None, :], states[:, :, None]]
    return {"choice": choice, "tie": tie, "actions": actions}
