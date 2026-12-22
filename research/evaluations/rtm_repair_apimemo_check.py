"""Independent token, intervention and restoration checks for anonymous calls."""

import numpy as np

_WIDTH = 18


def _array(r, key, shape, kinds="iu"):
    a = np.asarray(r[key])
    if a.shape != shape or a.dtype.kind not in kinds or not np.isfinite(a).all():
        raise ValueError(f"Invalid {key} shape, type or value")
    return a


def _tokens(r):
    inputs = np.asarray(r["inputs"])
    if (
        inputs.ndim != 3
        or inputs.shape[:2] != (25, 128)
        or inputs.dtype.kind not in "iu"
    ):
        raise ValueError("Expected 25 token controls on 128 prompt displays")
    lengths = _array(r, "tokens", (128,))
    locations = _array(r, "loc", (128, 3))
    values = _array(r, "values", (32, 2, 3, _WIDTH))
    if (values < 0).any() or any(
        (values[:, :, a] == values[:, :, b]).all(-1).any()
        for a, b in ((0, 1), (0, 2), (1, 2))
    ):
        raise ValueError("Invalid or indistinguishable output token sequences")

    # Each column selects the text in one fixed-width output slot. All
    # internal-only interventions retain the neutral token sequence.
    text = np.zeros((25, 2), dtype=int)
    for candidate in (1, 2):
        text[candidate] = candidate
        text[8 + candidate] = candidate
        text[14 + candidate, 0] = candidate
        text[16 + candidate, 1] = candidate
        text[20 + candidate] = (3 - candidate, candidate)

    for row, where in enumerate(locations):
        past, probe, newline = map(int, where)
        n = int(lengths[row])
        if not (
            0 <= past
            and past + _WIDTH < probe
            and probe + _WIDTH == newline
            and newline < n <= inputs.shape[2]
        ):
            raise ValueError("Invalid output spans or newline position")
        neutral = inputs[0, row]
        if (neutral[:n] < 0).any() or (neutral[n:] != -1).any():
            raise ValueError("Invalid prompt padding")
        expected = np.broadcast_to(neutral, inputs[:, row].shape).copy()
        for source, start in enumerate((past, probe)):
            expected[:, start : start + _WIDTH] = values[
                row // 4, source, text[:, source]
            ]
        if not np.array_equal(expected, inputs[:, row]):
            raise ValueError("Output, question or padding changed in an input control")


def _displacements(r):
    norm = _array(r, "checks", (25, 128, 3), "f")
    active = np.zeros((25, 3), dtype=bool)
    active[3:5, :2] = True
    active[5:7, 2] = True
    active[7:9] = True
    active[9:11, 2] = True
    active[11:13, [0, 2]] = True
    active[13:15, 1:] = True
    active[19:21] = True
    active[23:25] = True
    if (norm < 0).any() or ((norm > 0) != active[:, None, :]).any():
        raise ValueError("Missing intervention or unexpected hidden-state change")


def physical(r):
    """Return restored logit drift, paired preference changes and ordinary drift."""
    _tokens(r)
    _displacements(r)
    logits = _array(r, "logits", (25, 128, 2), "f").astype(float)
    error = _array(r, "ordinaryError", (24,), "f")
    first = _array(r, "ordinaryFirst", (24,))
    last = _array(r, "ordinaryLast", (24,))
    if (error < 0).any() or (first < 0).any() or (last < 0).any():
        raise ValueError("Invalid ordinary prompt control")
    reference = logits[7:9]
    restored = logits[23:25]

    def preferences(x):
        margin = x[..., 0] - x[..., 1]
        delta = margin[:, ::2] - margin[:, 1::2]
        return np.where(abs(delta) <= 1e-12, 0, np.sign(delta))

    return np.array(
        [
            abs(restored - reference).max(),
            np.count_nonzero(preferences(restored) != preferences(reference)),
            error.max(),
            np.count_nonzero(first != last),
        ],
        dtype=float,
    )
