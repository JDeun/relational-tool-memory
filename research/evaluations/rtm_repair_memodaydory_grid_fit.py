"""Two signed, centered low-rank transitions from layer 11 to layer 19."""

import numpy as np
from rtm_repair_memodaydory_recap_fit import balanced
from rtm_repair_memodaydory_site_fit import _unit

RANK = 8


def _transition(x, z):
    """Fit unit residuals with ridge penalty one, truncating the input SVD."""
    width = x.shape[1]
    center = x.mean(axis=0)
    response = _unit(z) - x
    residual = response.mean(axis=0)
    u, s, vh = np.linalg.svd(x - center, full_matrices=False)
    k = min(RANK, len(s))
    left = np.zeros((width, RANK))
    right = np.zeros((RANK, width))
    left[:, :k] = vh[:k].T
    gain = s[:k] / (1.0 + s[:k] ** 2)
    right[:k] = gain[:, None] * (u[:, :k].T @ (response - residual))
    return {
        "center": center,
        "residual": residual,
        "left": left,
        "right": right,
        "scale": np.linalg.norm(z, axis=1).mean(),
    }


def fit(x11, z19, y, others):
    """Use positive then negative branches and reads at 11,16,20,22,25,27,31,42.

    For a unit row x the predicted residual is
    residual + ((x - center) @ left) @ right. Only the readouts remain FP64.
    """
    if (
        not isinstance(y, np.ndarray)
        or y.shape != (8, 16)
        or y.dtype != np.bool_
        or y.all()
        or not y.any()
    ):
        raise ValueError("Both outcome groups are required in eight tools of 16 rows")
    if not isinstance(x11, np.ndarray) or x11.ndim != 3 or not x11.shape[-1]:
        raise ValueError("Expected layer 11 endpoints with nonempty width")
    width = x11.shape[-1]
    for rows, shape in (
        (x11, (*y.shape, width)),
        (z19, (*y.shape, width)),
        (others, (7, *y.shape, width)),
    ):
        if (
            not isinstance(rows, np.ndarray)
            or rows.shape != shape
            or rows.dtype != np.float32
            or not np.isfinite(rows).all()
        ):
            raise ValueError("Expected aligned finite FP32 endpoints")

    x = _unit(x11.astype(np.float64))
    z = z19.astype(np.float64)
    groups = [_transition(x[mask], z[mask]) for mask in (y, ~y)]
    with np.errstate(over="raise", invalid="raise"):
        params = {
            key: np.stack([group[key] for group in groups]).astype(np.float32)
            for key in groups[0]
        }
    reads = [balanced(x.reshape(-1, width), y.ravel())]
    for site in others:
        unit = _unit(site.astype(np.float64))
        reads.append(balanced(unit.reshape(-1, width), y.ravel()))
    params["read"] = np.stack(reads)
    if any(not np.isfinite(v).all() for v in params.values()):
        raise ArithmeticError("Nonfinite transition coefficients")
    return params
