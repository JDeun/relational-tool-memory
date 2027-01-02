"""R7182. Independent half-point counts for query gates and oracle bounds."""

import numpy as np


def totals(choice, u, active, index, passed):
    """Evaluate the fixed gate, threshold sweep and four bounds on one panel."""
    if (
        choice.shape != (2, 50, 128)
        or choice.dtype.kind not in "iuf"
        or not np.isin(choice, (-1, 0, 1)).all()
        or u.shape != (128,)
        or u.dtype.kind != "f"
        or not np.isfinite(u).all()
        or active.shape != (2, 128)
        or active.dtype.kind != "b"
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid choices, gate scores, activity or restoration flags")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid operation, language or side")
    group, lang, side = index.astype(np.int64).T
    if not (np.bincount(2 * group + lang, minlength=16) == 8).all():
        raise ValueError("Expected eight tickets per operation and language")

    points = 1 + choice.astype(np.int64) * (1 - 2 * side)
    late, both = points[:, 8], points[:, 7]
    use_both = np.abs(u) <= np.arange(9)[:, None] / 8
    gates = np.where(use_both, both[:, None], late[:, None])
    pair = np.maximum(late, both)
    four = np.maximum(pair, np.maximum(points[:, 4], points[:, 5]))
    bounds = np.stack(
        (pair, four, np.maximum(four, points[:, 6]), np.where(active, 2, late)),
        axis=1,
    )

    # Row zero retains all tickets. Each later row omits one operation pair.
    keep = (np.arange(-1, 8)[:, None] != group).astype(np.int64)
    counts = np.einsum("mrt,kt->kmr", points, keep)
    direct = np.maximum(counts[..., :2].max(-1), counts[..., 9:].max(-1))
    reference = np.stack((counts[..., 8], counts[..., 7], direct), axis=-1)
    primary = keep @ gates[:, 4].T
    delta = primary[..., None] - reference
    bound_gap = np.einsum("mrt,kt->kmr", bounds, keep) - direct[..., None]
    accepted = (100 * delta[0] >= 256) & (delta[1:] > 0).all(0) & passed[:, None]
    return {
        "mean": gates.sum(-1) / 256,
        "delta": delta[0] / 256,
        "leave": delta[1:] / 224,
        "accepted": accepted,
        "both": accepted.all(0),
        "upper": bounds.sum(-1) / 256,
        "boundGap": bound_gap[0] / 256,
        "boundLeave": bound_gap[1:] / 224,
    }
