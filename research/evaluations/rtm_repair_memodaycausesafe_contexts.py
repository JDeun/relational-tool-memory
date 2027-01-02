"""Check source and cause fallback independently at every observed site."""

import numpy as np
from rtm_repair_memodayprobepriority_verify import intervals as paired_intervals


def contexts(scores, ticks, cause, prior, diverse, truth, labels):
    """Count stale answers on each twin before pairing site copies and histories."""
    n = len(truth)
    if (
        not n
        or scores.shape != (2, 2, 24, 3, 3, 16, 16)
        or not np.isfinite(scores).all()
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected finite grids, twin worlds and paired binary answers")
    if diverse.shape != (n, 2, 2, 4, 32) or diverse.dtype != np.bool_:
        raise ValueError("Expected Boolean diversity flags at all phases")
    for data in (ticks, cause, prior):
        if data.shape != diverse.shape or data.dtype != np.uint8 or (data > 2).any():
            raise ValueError("Invalid source or cause")
    for route in (ticks, cause, prior, diverse):
        np.testing.assert_array_equal(route[..., :2, :], route[..., 2:, :])

    result = np.zeros((2, 2, 2, 3, 5, n, 16))
    for site in range(32):
        ctx = site % 16
        side = (truth[:, None, :, site] < 0).astype(np.intp)
        source, bank, old, allow = (
            a[..., 1, site] for a in (ticks, cause, prior, diverse)
        )
        # Flatten bank/source into nine possibilities. When evidence is
        # diverse, both partial fallbacks agree with unrestricted updating.
        normal = 3 * bank + source
        pooled = 6 + old
        routes = np.stack(
            (
                np.where(allow, normal, pooled),
                normal,
                pooled,
                np.where(allow, normal, 6 + source),
                np.where(allow, normal, 3 * bank + old),
            )
        )
        for j, arm in enumerate((0, 3, 4)):
            answers = scores[:, :, arm, :, :, ctx].reshape(2, 2, 9, 16) > 0
            hits = (answers[..., None] == labels[ctx]).sum(-2)
            selected = hits[:, :, routes, side]
            result[:, :, :, j, :, :, ctx] += selected.mean(-1).transpose(0, 1, 4, 2, 3)
    return result


def intervals(context):
    """Use the R9616 paired count bootstrap with the cautious arm first."""
    if (
        context.ndim != 7
        or context.shape[:5] != (2, 2, 2, 3, 5)
        or context.shape[-1] != 16
        or not context.shape[-2]
        or not np.isfinite(context).all()
    ):
        raise ValueError("Expected five paired intervention counts")
    # Group only the outer family/model/regime axes. All contrasts share
    # the same 4,096 draws of histories and contexts at seed 946101.
    flat = context.astype(float, copy=False).reshape(8, 3, 5, -1, 16)
    bounds = paired_intervals(flat)
    return bounds[:, :, 1:].reshape(2, 2, 2, 3, 4, 2)
