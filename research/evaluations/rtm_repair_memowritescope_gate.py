"""R8245. Calibrate a cosine write gate from pre-write training states only."""

import numpy as np


def _unit(rows):
    # Max scaling avoids overflow and underflow for large or tiny finite inputs.
    x = rows.astype(np.float64, copy=False)
    scale = np.abs(x).max(axis=1, keepdims=True)
    if not np.isfinite(scale).all() or (scale == 0).any():
        raise ValueError("Expected finite nonzero vectors and nondegenerate centers")
    scaled = x / scale
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def gate(train, test, general, group):
    """Fit the lowest held-out-family cosine and apply it to independent rows."""
    train, test, general, group = map(np.asarray, (train, test, general, group))
    for rows, n in ((train, 1024), (test, 1024), (general, 120)):
        if (
            rows.ndim != 2
            or rows.shape[0] != n
            or not rows.shape[1]
            or rows.shape[1] != train.shape[1]
            or rows.dtype.kind != "f"
        ):
            raise ValueError("Invalid hidden-state matrix")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected sixteen training families of eight sentences each")

    x = _unit(train)
    center = _unit(x.mean(axis=0, keepdims=True))[0]
    # Each sentence contributes eight consecutive rows. Hold out all 64
    # states of the same wording family before normalizing its reference.
    by_sentence = x.reshape(128, 8, -1)
    other = np.arange(16)[:, None] != group[None, :]
    refs = _unit((other.astype(np.float64) @ by_sentence.sum(axis=1)) / 960)
    loo = np.einsum("isd,id->is", by_sentence, refs[group]).reshape(1024)
    threshold = np.asarray(loo.min())
    cosine = np.concatenate((_unit(test) @ center, _unit(general) @ center))
    return {
        "center": center,
        "loo": loo,
        "threshold": threshold,
        "cosine": cosine,
        "allow": cosine >= threshold - 1e-12,
    }
