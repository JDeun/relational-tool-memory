"""R7365. Independent joint-mass check for shared and independent probe errors."""

from itertools import product

import numpy as np


def _decide(agree, both, split, mode):
    """Exact signs for agree, double disagreement, split, and unavailable."""
    posterior = 0
    differences = [0, 0, 0]
    for p, e in product((5, 10, 14, 19), (1, 4, 7)):
        # p, e, and r are in twentieths. Multiply the three component priors
        # by 40 and each current or peer observation probability by 1200.
        for r, prior in ((e, 20), (0, 20 - e), (20, e)):
            good = (3 * p, 20 - p, 20 - p)
            bad = (20 - p, 3 * p, 20 - p)
            right = [x * (20 - r) for x in good]
            wrong = [x * r for x in bad]
            matches = right[0] + wrong[0]
            conflict = right[1] + wrong[1]
            single = 2 * (right[2] + wrong[2])
            weight = prior * matches**agree * conflict**both * single**split
            if mode:
                k = mode - 1
                weight *= r**k * (20 - r) ** (2 - k)
            posterior += weight
            for i in range(3):
                differences[i] += weight * (right[i] - wrong[i])
    # The normalizer excludes the current slot. Both sides of a tie retain
    # the existing record, including when no direction is available.
    threshold = 1200 * posterior
    return [
        (1 if value > 0 else -1) if abs(value) * 10**12 > threshold else 0
        for value in differences
    ] + [0]


def verify(old, state):
    """Check each reachable count pair, including skipped and unresolved slots."""
    bins, category, aligned = (
        np.asarray(old[key]) for key in ("bins", "category", "aligned")
    )
    state = np.asarray(state)
    if (
        bins.shape != (136, 2)
        or bins.dtype.kind not in "iu"
        or category.shape != (16, 4, 2)
        or category.dtype.kind not in "iu"
        or not np.isin(category, range(4)).all()
        or aligned.shape != category.shape
        or aligned.dtype.kind not in "iu"
        or not np.isin(aligned, range(4)).all()
        or state.shape != (4, 16, 4, 2, 136)
        or state.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid batch policy or category layout")
    counts = [tuple(map(int, row)) for row in bins]
    if set(counts) != {(b, s) for b in range(16) for s in range(16 - b)}:
        raise ValueError("Invalid peer counts")
    available = category[:, 0, 0] != 3
    np.testing.assert_array_equal(
        category != 3, np.broadcast_to(available[:, None, None], category.shape)
    )
    original = np.arange(4)[:, None, None]
    for mode in range(4):
        active = available.copy()
        if mode:
            active[[0, 11]] = False
        for usable in (True, False):
            slots = np.flatnonzero(active == usable)
            if not len(slots):
                continue
            n = int(active.sum()) - int(usable)
            keep = [j for j, (b, s) in enumerate(counts) if b + s <= n]
            if usable:
                directions = np.array(
                    [
                        _decide(n - b - s, b, s, mode)
                        for b, s in (counts[j] for j in keep)
                    ]
                ).T
            for slot in slots:
                actual = state[mode, slot][:, :, keep]
                if usable:
                    match = directions[category[slot]]
                    target = aligned[slot, ..., None]
                    expected = np.where(
                        match > 0, target, np.where(match < 0, target ^ 1, original)
                    )
                else:
                    expected = np.broadcast_to(original, actual.shape)
                np.testing.assert_array_equal(actual, expected)
