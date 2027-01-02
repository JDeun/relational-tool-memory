"""R7398. Independent held-out paired logits and SVD ridge contrasts."""

import numpy as np


def _vote(scores):
    return np.where(abs(scores) <= 1e-12, 0, np.sign(scores)).astype(np.int8)


def _readout(calibration, queries):
    """Map arbitrary calibration targets to held-out paired prediction margins."""
    u, singular, vh = np.linalg.svd(calibration, full_matrices=False)
    return ((queries @ vh.T) * (singular / (singular**2 + 0.1))) @ u.T


def _ridge(route, hidden):
    x = hidden.astype(float)
    size = np.linalg.norm(x, axis=1, keepdims=True)
    if not (np.isfinite(size) & (size > 0)).all():
        raise ValueError("Missing or invalid neutral states")
    x /= size
    fit = x[:64]
    queries = x[64::2] - x[65::2]
    target = np.where(route[:64, 2] == route[:64, 3], 1, -1)
    item = route[:64, 0].astype(int)
    flips = (np.arange(256)[None, :] >> item[:, None]) & 1
    variants = target[:, None] * (1 - 2 * flips)
    null = _vote(_readout(fit, queries) @ variants)

    language = route[64::2, 1]
    first = np.empty((128, 3), np.int8)
    first[:, 0] = null[:, 0]
    for train in (0, 1):
        keep = route[:64, 1] == train
        predictions = _vote(_readout(fit[keep], queries) @ target[keep])
        same = language == train
        first[same, 1] = predictions[same]
        first[~same, 2] = predictions[~same]
    return np.stack((first, -first), axis=1), null


def reconstruct(route, logits, hidden, selected):
    """Use the frozen intervention and the first eight items for calibration."""
    route, logits, hidden, selected = map(np.asarray, (route, logits, hidden, selected))
    if (
        route.shape != (320, 5)
        or route.dtype.kind not in "iu"
        or not np.array_equal(route[:, :4], list(np.ndindex(40, 2, 2, 2)))
        or not np.array_equal(route[::2, 4], route[1::2, 4])
        or logits.shape != (23, 320, 2)
        or logits.dtype.kind not in "iuf"
        or not np.isfinite(logits).all()
        or hidden.ndim != 2
        or hidden.shape[0] != 320
        or not hidden.shape[1]
        or hidden.dtype.kind not in "iuf"
        or selected.shape != ()
        or selected.dtype.kind not in "iu"
        or not 0 <= int(selected) < 9
    ):
        raise ValueError("Invalid key readout or selected intervention")
    # Each stage is reduced to one real-valued margin before subtraction.
    a, b = np.moveaxis(logits[:, 64:].astype(float), -1, 0)
    margins = (a[:, ::2] - b[:, ::2]) - (a[:, 1::2] - b[:, 1::2])
    columns = []
    for start in (1, 3 + 2 * int(selected)):
        pair = margins[start : start + 2].T
        columns.extend((pair, pair - margins[0, :, None], pair - pair[:, ::-1]))
    ridge, null = _ridge(route, hidden)
    votes = np.concatenate((_vote(np.stack(columns, axis=-1)), ridge), axis=-1)
    return votes, null
