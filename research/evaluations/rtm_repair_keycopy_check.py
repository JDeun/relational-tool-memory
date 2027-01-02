"""R7404. Check token-level controls and the observed displacement of each copy."""

import numpy as np


def _array(r, key, shape, kinds="iu"):
    x = np.asarray(r[key])
    if x.shape != shape or x.dtype.kind not in kinds or not np.isfinite(x).all():
        raise ValueError(f"Invalid {key} layout or values")
    return x


def _tokens(r):
    ids = np.asarray(r["inputs"])
    if ids.ndim != 3 or ids.shape[:2] != (5, 320) or ids.dtype.kind not in "iu":
        raise ValueError("Expected five token controls per prompt")
    lengths = _array(r, "tokens", (320,))
    tags = _array(r, "tags", (4,))
    positions = _array(r, "loc", (320, 5))
    if (
        len(set(tags)) != 4
        or (tags < 0).any()
        or (lengths <= 0).any()
        or (lengths > ids.shape[-1]).any()
    ):
        raise ValueError("Invalid prompt lengths or marker tokens")
    for row, locations in enumerate(positions):
        first, n, second, k, end = map(int, locations)
        length = int(lengths[row])
        start = end - max(n, k)
        if not (
            n > 0
            and k > 0
            and first >= 0
            and first + n <= second
            and second + k <= start
            and end < length
        ):
            raise ValueError("Overlapping source, destination, or question")
        inputs = ids[:, row]
        if (inputs[:, :length] < 0).any() or (inputs[:, length:] != -1).any():
            raise ValueError("Incorrect token padding or unequal control lengths")
        neutral = inputs[0]
        if neutral[end - 1] != tags[1] or (neutral[start : end - 1] != tags[0]).any():
            raise ValueError("Incorrect neutral destination")
        # Rebuild each *whole* control from the unmodified token stream so
        # changes to the object descriptions or question are caught as well.
        for key, (source, width) in enumerate(((first, n), (second, k))):
            copied = neutral.copy()
            copied[end - width : end] = neutral[source : source + width]
            numbered = neutral.copy()
            numbered[end - 1] = tags[2 + key]
            if not np.array_equal(inputs[1 + key], copied) or not np.array_equal(
                inputs[3 + key], numbered
            ):
                raise ValueError("Incorrect explicit name or number control")


def _displacement(r):
    levels = _array(r, "levels", (3,))
    shared = int(_array(r, "shared", ()))
    if not 1 == levels[0] < levels[1] < levels[2] < shared:
        raise ValueError("Expected distinct copy layers before sharing")
    traces = _array(r, "checks", (25, 320, 3), "f").astype(float)
    if traces[[0, 1, 2, 23, 24]].any() or (traces < 0).any():
        raise ValueError("Invalid displacement on a control or negative magnitude")
    source, movement, residual = np.moveaxis(traces[3:23], -1, 0)
    scale = np.array([0.5, 0.5, 1, 1, 1.5, 1.5] * 3 + [1, 1])[:, None]
    if (
        (source <= 0).any()
        or (movement <= 0).any()
        or (residual > 1e-5).any()
        or not np.allclose(movement, scale * source, rtol=1e-5, atol=1e-5)
    ):
        raise ValueError("Incomplete or inconsistent normalized intervention")
    # A multiplier cannot change the incoming source/destination difference.
    paths = source[:18].reshape(3, 3, 2, 320)
    if not np.allclose(paths, paths[:, :1], rtol=1e-5, atol=1e-5) or not np.allclose(
        traces[21:23], traces[[18, 17]], rtol=1e-5, atol=1e-5
    ):
        raise ValueError("Changed source path across scales or repeated copies")


def physical(r):
    """Return maximum logit drift, changed paired votes, and ordinary checks."""
    _tokens(r)
    _displacement(r)
    logits = _array(r, "logits", (25, 320, 2), "f").astype(float)
    error = _array(r, "ordinaryError", (24,), "f")
    before = _array(r, "ordinaryFirst", (24,))
    after = _array(r, "ordinaryLast", (24,))
    if (error < 0).any() or (before < 0).any() or (after < 0).any():
        raise ValueError("Invalid ordinary-question controls")
    margin = logits[..., 0] - logits[..., 1]
    paired = margin[:, ::2] - margin[:, 1::2]
    votes = np.where(abs(paired) <= 1e-12, 0, np.sign(paired))
    repeat, reference = [21, 22], [18, 17]
    drift = abs(logits[repeat] - logits[reference]).max((1, 2))
    changes = np.count_nonzero(votes[repeat] != votes[reference], axis=1)
    return np.array(
        [*drift, *changes, error.max(), np.count_nonzero(before != after)], dtype=float
    )
