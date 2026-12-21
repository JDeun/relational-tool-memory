"""R7257. NumPy replay of the constrained query-marker displacement."""

import numpy as np

_EPS = 1e-12


def rebuild(hidden, signs, variant, d, axis, polarity):
    """Return the unnormalized edited query and both signed local projections."""
    hidden, signs, variant, d, axis = map(np.asarray, (hidden, signs, variant, d, axis))
    if (
        hidden.ndim != 3
        or hidden.shape[1] != 5
        or min(hidden.shape) == 0
        or hidden.dtype != np.float32
        or not np.isfinite(hidden).all()
    ):
        raise ValueError("Expected finite FP32 marker states of shape (B,5,D)")
    batch, _, width = hidden.shape
    if (
        signs.shape != (batch, 4)
        or signs.dtype.kind not in "iuf"
        or not np.isin(signs, (-1, 1)).all()
        or variant.shape != (batch, 4)
        or variant.dtype.kind not in "iuf"
        or not np.isin(variant, (0, 1)).all()
    ):
        raise ValueError("Invalid labels or input variants")
    if (
        d.shape != (batch,)
        or d.dtype.kind not in "iuf"
        or not np.isfinite(d).all()
        or (np.abs(d.astype(float)) > 1).any()
        or axis.shape != (width,)
        or axis.dtype.kind not in "iuf"
        or not np.isfinite(axis).all()
        or not isinstance(polarity, (int, np.integer))
        or isinstance(polarity, bool)
        or polarity not in (-1, 0, 1)
    ):
        raise ValueError("Invalid relation score, output axis or polarity")
    x = hidden.astype(np.float64)
    axis = axis.astype(np.float64)
    lengths = np.linalg.norm(x, axis=2)
    if (lengths == 0).any() or abs(np.linalg.norm(axis) - 1) > 1e-6:
        raise ValueError("Need nonzero markers and a unit output axis")
    unit = x / lengths[..., None]
    q = unit[:, 4]

    # Sorting by variant and then sign puts each positive endpoint first.
    code = 2 * variant.astype(int) + (signs < 0)
    if (np.sort(code, axis=1) != np.arange(4)).any():
        raise ValueError("Each input needs opposite labels")
    ordered = np.take_along_axis(
        unit[:, :4], np.argsort(code, axis=1)[..., None], axis=1
    )
    pos, neg = ordered[:, ::2], ordered[:, 1::2]
    span = pos - neg
    separation = (span**2).sum(-1)
    # Twice the offset from each midpoint projected onto the full span.
    numerator = ((2 * q[:, None] - pos - neg) * span).sum(-1)
    part = np.divide(
        numerator, separation, out=np.zeros_like(numerator), where=separation > 4 * _EPS
    )
    part = np.clip(part, -1, 1)
    change = np.einsum("bv,bvd->bd", d.astype(float)[:, None] - part, span) / 4

    # Use a batched Householder QR basis for the joint subspace. At the
    # prescribed rank cutoff, remove only the component parallel to q.
    residual = axis - (q @ axis)[:, None] * q
    rank_two = (residual**2).sum(1) > _EPS
    vector = change - (change * q).sum(1, keepdims=True) * q
    if rank_two.any():
        first = q[rank_two]
        columns = np.stack((first, np.broadcast_to(axis, first.shape)), axis=-1)
        basis, _ = np.linalg.qr(columns, mode="reduced")
        original = change[rank_two, :, None]
        projection = basis @ (basis.swapaxes(1, 2) @ original)
        vector[rank_two] = (original - projection)[..., 0]

    scale = np.maximum(1, 10 * np.linalg.norm(vector, axis=1))
    edited = x[:, 4] + (int(polarity) * lengths[:, 4] / scale)[:, None] * vector
    return edited.astype(np.float32), part
