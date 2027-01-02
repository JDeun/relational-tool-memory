"""Independent scalar audit of endpoint exits under training-situation revisions."""

import numpy as np


def _answer(score, own, partner):
    if abs(own) >= 0.25:
        return own > 0
    if abs(partner) >= 0.25 and abs(score) >= 0.25:
        return (partner > 0) ^ (score > 0)
    return None


def _routes(variants):
    score, own, partner = variants[0]
    initial = _answer(score, own, partner)
    if initial is None:
        return None, None, None
    same_answer = same_source_signs = True
    for z, a, b in variants[1:]:
        # The answer may survive a switch of source, and a stable source
        # can lose confidence. Check these two criteria independently.
        if _answer(z, a, b) != initial:
            same_answer = False
        if abs(own) >= 0.25:
            if (a > 0) != (own > 0):
                same_source_signs = False
        elif (b > 0) != (partner > 0) or (z > 0) != (score > 0):
            same_source_signs = False
    return (
        initial,
        initial if same_answer else None,
        initial if same_source_signs else None,
    )


def verify(z, o, stop, pred, full):
    """Validate all three stopping rules and both full-method fallbacks."""
    if type(z) is not np.ndarray or z.ndim != 2 or not z.size:
        raise ValueError("Expected nonempty variants and pairs")
    count, n = z.shape
    for array, shape, dtype, name in (
        (z, (count, n), np.float64, "relation"),
        (o, (count, n, 2), np.float64, "orientation"),
        (stop, (3, n, 2), np.bool_, "stop"),
        (pred, (2, 3, n, 2), np.bool_, "predictions"),
        (full, (2, n, 2), np.float32, "full margins"),
    ):
        if (
            type(array) is not np.ndarray
            or array.shape != shape
            or array.dtype != dtype
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid {name}")
    for i in range(n):
        for side in (0, 1):
            variants = list(
                zip(
                    z[:, i].tolist(),
                    o[:, i, side].tolist(),
                    o[:, i, 1 - side].tolist(),
                    strict=True,
                )
            )
            for r, answer in enumerate(_routes(variants)):
                if stop[r, i, side] != (answer is not None):
                    raise ValueError(
                        f"Incorrect stop at pair {i}, side {side}, route {r}"
                    )
                for method in (0, 1):
                    expected = full[method, i, side] > 0 if answer is None else answer
                    if pred[method, r, i, side] != expected:
                        raise ValueError(
                            f"Incorrect prediction at pair {i}, side {side}, route {r}, method {method}"
                        )
    return True
