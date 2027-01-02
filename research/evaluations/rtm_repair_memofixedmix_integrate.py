"""Integrate fixed votes under the R7991 one-call audit and recheck laws."""

import numpy as np
from rtm_repair_memomix_score import audits, events


def _masses():
    # Pool the selected and fresh audit counts by new-value weight.
    # The initial trust profile still depends on both original audits.
    i, k = np.indices((13, 13))
    same = np.zeros((3, 4, 2, 2, 2))
    opposite = np.empty((3, 4, 2, 2, 2, 3, 2))
    for slot in (0, 1):
        history = audits(slot)
        weights = np.stack(
            [history[..., mask].sum(-1) for mask in (i < k, i == k, i > k)], -1
        )
        # R7991 already includes uniform truth. Average slots and original
        # rate pairs only after joining each observation to its audit law.
        outcomes = events(slot)
        mass = outcomes / (2 * outcomes.shape[0])
        same += np.einsum("paq,aqhbt->pqhbt", weights.sum(-1), mass[..., 0, :])
        opposite[..., slot, :, :] = np.einsum(
            "paqw,aqhbt->pqhbwt", weights, mass[..., 1, :]
        )
    total = same.sum((0, 2, 3)) + opposite.sum((0, 2, 3, 4, 5))
    np.testing.assert_allclose(total, 0.5, atol=1e-12, rtol=0)
    return same, opposite


def integrate(base, flip):
    """Average accuracy and disagreement with method zero by model, field and rate.

    Base votes use axes model, profile, tool, order, old and recent version,
    method. Opposite-version votes insert slot and fresh weight (25%, 50%,
    75%) immediately before method. A tie earns half credit and counts as
    disagreement with a nonzero vote.
    """
    base, flip = np.asarray(base), np.asarray(flip)
    if (
        base.shape[:-1] != (2, 3, 64, 2, 2, 2)
        or not base.shape[-1]
        or flip.shape != (*base.shape[:-1], 2, 3, base.shape[-1])
    ):
        raise ValueError("Expected paired base and opposite-version votes")
    if any(
        v.dtype.kind not in "iuf" or not np.isin(v, (-1, 0, 1)).all()
        for v in (base, flip)
    ):
        raise ValueError("Expected votes of -1, 0 or 1")

    groups = np.full((2, 16, 4, base.shape[-1]), 0.5)
    changed = np.zeros_like(groups)
    for votes, mass in zip((base, flip), _masses(), strict=True):
        # Flatten the shared version and optional slot/weight axes. Compare
        # votes before averaging the four tools and two orders in each field.
        rows = votes.reshape(2, 3, 16, 4, 2, -1, base.shape[-1])
        joint = mass.reshape(3, 4, -1, 2)
        signed = joint[..., 0] - joint[..., 1]
        diff = rows != rows[..., :1]
        groups += np.einsum("pqd,mpfdk->mfqk", signed, rows.mean((3, 4))) / 2
        changed += np.einsum("pqd,mpfdk->mfqk", joint.sum(-1), diff.mean((3, 4)))
    return {"groups": groups, "changed": changed}
