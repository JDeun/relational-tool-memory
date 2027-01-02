"""R7101. Reconstruct tag assignments and writes independently of the model runner."""

import numpy as np

_SHAPE = (16, 128, 2, 4)


def _read(source, key, shape, kinds):
    arr = source.get(key)
    if (
        not isinstance(arr, np.ndarray)
        or arr.shape != shape
        or arr.dtype.kind not in kinds
        or not np.isfinite(arr).all()
    ):
        raise ValueError(f"Invalid {key}")
    return arr


def _episodes(data):
    canonical = np.array(list(np.ndindex(8, 2, 2, 2)))
    history = _read(data, "historyIndex", (64, 4), "iu")
    receipt = _read(data, "receipt", (64,), "if")
    if not np.array_equal(history, canonical) or not np.array_equal(
        receipt, 1 - 2 * canonical[:, 2]
    ):
        raise ValueError("Invalid historical assignments")
    index = _read(data, "index", (128, 3), "iu")
    entries, counts = np.unique(index, axis=0, return_counts=True)
    if not np.array_equal(entries, list(np.ndindex(8, 2, 2))) or (counts != 4).any():
        raise ValueError("Expected four requests per pair, language and side")
    block = index[:, 0].astype(int) * 2 + index[:, 1].astype(int)
    order = _read(data, "order", (128, 4), "iu")
    if not np.array_equal(np.sort(order, axis=1), 4 * block[:, None] + np.arange(4)):
        raise ValueError("Expected a permutation of the four matching episodes")
    return block, order.astype(int), receipt.astype(int)


def _tags(raw, block, order, receipt):
    for key, shape in (("tokens", (128, 2)), ("historyTokens", (64, 3))):
        counts = _read(raw, key, shape, "iu")
        if (counts <= 0).any() or (counts != counts[:, :1]).any():
            raise ValueError(f"Missing or unpaired {key}")
    ids = _read(raw, "tagIds", (3,), "iu")
    if (ids < 0).any() or np.unique(ids).size != 3:
        raise ValueError("Expected distinct tag IDs")

    clean = receipt[order][:, None, :] * np.array([1, -1])[None, :, None]
    labels = np.zeros(_SHAPE, dtype=int)
    labels[7:] = clean
    for j, signs in enumerate(((1, 1), (-1, -1), (-1, 1), (1, -1), (0, 1), (1, 0))):
        by_variant = np.asarray(signs)[order % 2]
        labels[j + 1] = labels[j + 8] = clean * by_variant[:, None, :]
    labels[14, block // 2 == 2] *= -1
    if not np.array_equal(_read(raw, "labels", _SHAPE, "if"), labels):
        raise ValueError("Incorrect tag signs, variant or display order")
    # Positive and negative signs index A and B directly in [?, A, B].
    marker = np.full(_SHAPE, ids[0], dtype=ids.dtype)
    marker[1:7] = ids[labels[1:7]]
    if not np.array_equal(_read(raw, "marker", _SHAPE, "iu"), marker):
        raise ValueError("Unexpected tokens at episode tag positions")
    return labels


def _states(raw):
    bank = raw.get("bank")
    if not isinstance(bank, np.ndarray) or bank.ndim != 3 or not bank.shape[-1]:
        raise ValueError("Invalid isolated tag states")
    width = bank.shape[-1]
    bank = _read(raw, "bank", (64, 3, width), "f")
    hidden = _read(raw, "hidden", (128, 2, 5, width), "f")
    for states in (bank, hidden):
        if states.dtype != np.float32 or not states.any(axis=-1).all():
            raise ValueError("Expected nonzero FP32 states")
    return bank.astype(float), hidden


def physical(data, raw):
    """Maximum absolute errors for relative write length and signed projection."""
    block, order, receipt = _episodes(data)
    labels = _tags(raw, block, order, receipt)
    bank, hidden = _states(raw)
    delta = _read(raw, "delta", _SHAPE, "f")
    dot = _read(raw, "dot", _SHAPE, "f")
    inactive = labels == 0
    inactive[:7] = True
    if (delta < 0).any() or delta[inactive].any() or dot[inactive].any():
        raise ValueError("Negative length or nonzero write to an inactive tag")
    steps = bank - bank[:, :1]
    contrast = bank[:, 1] - bank[:, 2]
    error = np.zeros(2)
    for pair in range(16):
        rows = np.flatnonzero(block == pair)
        episodes = order[rows]
        before = hidden[rows, :, :4].astype(float)
        squared = (before * before).sum(axis=-1)
        shared = steps[4 * pair : 4 * pair + 4].mean(axis=0)
        direction = contrast[episodes][:, None]
        for stage in range(7, 16):
            signs = labels[stage, rows]
            step = shared[signs] if stage == 7 else steps[episodes[:, None], signs]
            edited = (before + step).astype(np.float32)
            if not np.isfinite(edited).all():
                raise ValueError("Nonfinite edited tag")
            actual = edited.astype(float) - before
            norm = np.linalg.norm(actual, axis=-1) / np.sqrt(squared)
            projection = (actual * direction).sum(axis=-1) / squared
            err = [
                np.abs(delta[stage, rows] - norm).max(),
                np.abs(dot[stage, rows] - projection).max(),
            ]
            error = np.maximum(error, err)
    if (error > 2e-6).any():
        raise ValueError(f"Tag write reconstruction failed: {error}")
    return error
