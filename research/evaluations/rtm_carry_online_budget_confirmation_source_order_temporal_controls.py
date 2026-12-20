"""R5723–5724. Direct frequency estimates and two-state predictive filtering."""

from numbers import Real

import numpy as np


def _matches(catalog):
    records = np.asarray(catalog)
    if (
        records.shape != (64, 2, 3)
        or records.dtype.kind not in "iub"
        or not ((records == 0) | (records == 1)).all()
        or len(np.unique(records.reshape(64, 6), axis=0)) != 64
    ):
        raise ValueError("Expected all 64 distinct binary sentinel/target histories")
    return records[:, 0] == records[:, 1]


def frequency(catalog, counts, hits):
    """Return coupling estimates by ordered matches, match count and exact row.

    Counts and hits are per catalog row. Pool raw counts before adding one
    success and one failure per group, including groups with no observations.
    """
    matches = _matches(catalog)
    counts, hits = np.asarray(counts), np.asarray(hits)
    for x in (counts, hits):
        if (
            x.shape != (64,)
            or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()
            or (x < 0).any()
            or not (x == np.floor(x)).all()
        ):
            raise ValueError("Expected 64 nonnegative integer frequencies")
    if (hits > counts).any():
        raise ValueError("Agreement counts cannot exceed the number of histories")

    def pooled(group):
        total = np.bincount(group, weights=counts)
        agreed = np.bincount(group, weights=hits)
        probability = (agreed + 1) / (total + 2)
        return np.clip(2 * probability[group] - 1, 0, 1)

    return np.column_stack(
        [
            pooled(matches @ [4, 2, 1]),
            pooled(matches.sum(axis=1)),
            pooled(np.arange(64)),
        ]
    )


def filtering(catalog, rate):
    """Predict coupling at event four after observing only the first three pairs.

    State order is independent, coupled. At rate one some histories are
    impossible, so no conditional law exists on the complete catalog.
    """
    matches = _matches(catalog)
    if not isinstance(rate, Real) or isinstance(rate, bool) or not 0 <= rate <= 1:
        raise ValueError("Expected a switching probability in [0,1]")
    r = float(rate)
    transition = np.array([[1 - r, r], [r, 1 - r]])
    prior = np.full((64, 2), 0.5)
    for agreement in matches.T:
        # A specific pair has likelihood 1/4 in the independent state and
        # 1/2 for equal directions (zero otherwise) in the coupled state.
        prior[:, 0] *= 0.25
        prior[:, 1] *= 0.5 * agreement
        evidence = prior.sum(axis=1, keepdims=True)
        if (evidence == 0).any():
            raise ValueError("Switching law assigns zero mass to a catalog history")
        prior = (prior / evidence) @ transition
    return prior[:, 1].copy()
