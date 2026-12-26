"""R7173. Independent integer counts for the query-conditioned write."""

import numpy as np

_CONTROLS = (0, 2, 3, 4, 5, 6, 8)
_MINIMUM_PP = np.array([3, 1, 1, 1, 1, 1, 1, 1])


def _contrasts(points):
    """Maximize separately by model on only the retained operation pairs."""
    direct = np.maximum(points[..., :2].max(-1), points[..., 9:].max(-1))
    reference = np.concatenate([points[..., _CONTROLS], direct[..., None]], axis=-1)
    return points[..., 7, None] - reference


def totals(choice, index, passed):
    """Score two models using half credit for ties and exact threshold comparisons."""
    if (
        choice.shape != (2, 50, 128)
        or choice.dtype.kind not in "iuf"
        or not np.isin(choice, (-1, 0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError(
            "Expected 50 ternary choices and restoration flags for two models"
        )
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid operation, language or side")
    group, lang, side = index.astype(np.int64).T
    slot = 2 * group + lang
    if not (np.bincount(slot, minlength=16) == 8).all():
        raise ValueError("Expected eight tickets per operation and language")

    # Two points for a correct decision, one for a tie. Pool the eight
    # requests per slot before deriving both marginal breakdowns.
    points = 1 + choice.astype(np.int64) * (1 - 2 * side)
    rows = np.argsort(slot).reshape(8, 2, 8)
    cells = points[..., rows].sum(-1).transpose(2, 3, 0, 1)
    groups = cells.sum(1)
    full = groups.sum(0)
    delta = _contrasts(full)
    leave = _contrasts(full - groups)
    accepted = (100 * delta >= 256 * _MINIMUM_PP) & (leave > 0).all(0) & passed[:, None]
    return {
        "mean": full / 256,
        "group": groups / 32,
        "language": cells.sum(0) / 128,
        "delta": delta / 256,
        "leave": leave / 224,
        "accepted": accepted,
        "both": accepted.all(0),
        "adopt": np.asarray(accepted.all()),
    }
