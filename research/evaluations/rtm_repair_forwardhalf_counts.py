"""R7377. Recount the eight-inspection policies from total split counts."""

from math import comb

import numpy as np


def _selected(split):
    """Expected fractions of all slots checked, by policy and agreement status."""
    # Conditional on the total split count, the number checked in each
    # stratum is deterministic for both priorities, and half in expectation
    # for sampling eight slots uniformly without replacement.
    k = np.arange(17)
    mass = np.array([comb(16, int(n)) for n in k]) * split**k * (1 - split) ** (16 - k)
    taken = np.stack((np.minimum(k, 8), k / 2, np.maximum(k - 8, 0)))
    checked_split = taken @ mass
    return np.column_stack((8 - checked_split, checked_split)) / 16


def _environment(rates, p, error):
    w = (1 - p) / 3
    base = (p, w, w, w)
    shares = np.array([p + w, 2 * w])
    selected = _selected(shares[1])
    skipped = shares - selected
    # Average within each stratum before applying the allocation. A checked
    # ticket sees the noisy probe, whereas an unchecked ticket uses no reply.
    before = np.zeros((2, 2, 8, 3))
    after = np.zeros_like(before)
    off = np.zeros((2, 8))
    for world, damage in np.ndindex(2, 4):
        slot = int(damage >= 2)
        state = damage ^ world
        weight = base[damage] / (2 * shares[slot])
        unobserved = rates[world, :, state, 0]
        off += (base[damage] / 2) * unobserved[..., 0]
        before[slot, ..., 0] += weight * unobserved[..., 1]
        # When histories agree, the 7:1 prior dominates either 4:1 reply.
        # On split histories no-probe direct predictions are ties.
        before[slot, ..., 1:] += weight * (0.5 if slot else unobserved[..., 3:4])
        observed = rates[world, :, state, :, :, 2:]
        after[slot] += weight * (
            (1 - error) * observed[:, world] + error * observed[:, 1 - world]
        )
    grouped = np.einsum("as,smgt->mgat", skipped, before)
    grouped += np.einsum("as,smgt->mgat", selected, after)
    full = np.einsum("s,smg->mg", shares, after[..., 0])
    agreement = p / (p + w)
    ceiling = skipped @ [agreement, 0.5] + selected @ [
        max(agreement, 1 - error),
        1 - error,
    ]
    return grouped, ceiling, full, off


def counts(index, truth, raw):
    """Integrate both worlds, all history errors and the checked-slot budget."""
    index, truth, raw = map(np.asarray, (index, truth, raw))
    if (
        index.ndim != 2
        or index.shape[0] != 128
        or index.shape[1] < 1
        or index.dtype.kind not in "iu"
        or not np.array_equal(np.sort(index[:, 0]), np.repeat(np.arange(8), 16))
        or truth.shape != (2, 128)
        or not np.isin(truth, (-1, 1)).all()
        or raw.shape != (2, 4, 2, 128, 252)
        or not np.isin(raw, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid operation index, world answers or method votes")
    votes = np.take(raw, [0, 3, 5, 249, 251], axis=-1)
    target = truth[:, None, None, None, :, None]
    credit = np.where(votes == 0, 0.5, target == votes)
    rates = np.stack(
        [credit[..., index[:, 0] == g, :].mean(4) for g in range(8)], axis=4
    )
    rows = [
        _environment(rates, p, e)
        for p in (0.25, 0.50, 0.70, 0.95)
        for e in (0.05, 0.20, 0.35)
    ]
    groups, ceiling, full, off = zip(*rows, strict=True)
    return {
        "groups": np.stack(groups, axis=1),
        "ceiling": np.stack(ceiling),
        "full": np.stack(full, axis=1),
        "off": np.stack(off, axis=1),
    }
