"""R6352. Label-free limits on the primary reader's first-inspection advantage."""

import numpy as np


def bound(choices, cases, law, rates):
    """Return disagreement, local upper bound and single-topic-per-notice bound.

    The same topic is required across all histories, linkages, environments and
    change rates for one notice. No relationship between notices is assumed.
    """
    choices, cases = map(np.asarray, (choices, cases))
    law, rates = (np.asarray(x, dtype=np.float64) for x in (law, rates))
    if (
        choices.ndim != 6
        or choices.shape[:2] != (2, 2)
        or not choices.shape[2]
        or choices.shape[3:] != (48, 4, 64)
        or choices.dtype.kind not in "biu"
        or not np.isin(choices, (0, 1)).all()
    ):
        raise ValueError("invalid binary inspection decisions")
    if (
        cases.shape != (4, 2)
        or cases.dtype.kind not in "biu"
        or not np.isin(cases, (0, 1)).all()
        or len(np.unique(cases, axis=0)) != 4
    ):
        raise ValueError("expected the four linkage combinations")
    if (
        law.shape != (3, 64, 2)
        or not np.isfinite(law).all()
        or (law < 0).any()
        or not np.allclose(law.sum(axis=(1, 2)), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("invalid history and winner distribution")
    if rates.shape != (4, 3) or not np.all((rates >= 0) & (rates <= 1)):
        raise ValueError("expected four sets of change probabilities")
    high, low, both = rates.T
    if np.any((low > high) | (both > low) | (high + low - both > 1 + 1e-14)):
        raise ValueError("inconsistent change rates")

    # Mix joint masses before conditioning. Multiplying the conditional bias
    # by the history mass cancels its denominator, including on null histories.
    mixed = law.mean(axis=0)
    history = mixed.sum(axis=-1)
    # For topic zero, winner 0 uses the relation column, winner 1 the episode.
    # Topic one negates this signed difference between the two risks.
    signed = (2.0 * cases[:, ::-1] - 1.0) @ mixed.T
    difference = np.subtract(choices[:, :, :1], choices, dtype=np.int8)
    changed = difference != 0
    disagreement = (changed @ history).mean(axis=(-2, -1))
    # After the purchased check only the other operation can cause failure.
    scale = (high - low).mean()
    loose = (
        scale * np.einsum("...ch,ch->...", changed, np.abs(signed)).mean(axis=-1) / 4
    )
    relative = np.einsum("...ch,ch->...", difference, signed) / 4
    tight = scale * np.abs(relative).mean(axis=-1)
    return disagreement, loose, tight
