"""Independent scalar replay of six early-exit and endpoint-transfer routes."""

import numpy as np


def _exit(route, own, other, relation):
    """Return the early answer or None if this endpoint needs a full margin."""
    if abs(own) >= 0.25:
        return own > 0
    conflict = relation > 0
    certain = abs(relation) >= 0.25
    if abs(other) >= 0.25:
        partner = other > 0
        if route == 3:
            return partner
        if route == 4 or (route in (1, 5) and certain):
            return partner ^ conflict
        if route == 2 and certain:
            return partner ^ (not conflict)
    elif route == 5 and certain and ((own > 0) != (other > 0)) == conflict:
        return own > 0
    return None


def verify(z, o, full, exitmask, pred):
    """Check all early-exit flags and both methods' final binary predictions."""
    if type(z) is not np.ndarray or z.ndim != 1 or not len(z):
        raise ValueError("Expected nonempty relation scores")
    n = len(z)
    for arr, shape, dtype, name in (
        (z, (n,), np.float64, "relation"),
        (o, (n, 2), np.float64, "orientation"),
        (full, (2, n, 2), np.float32, "full margins"),
        (exitmask, (6, n, 2), np.bool_, "exit mask"),
        (pred, (2, 6, n, 2), np.bool_, "predictions"),
    ):
        if (
            type(arr) is not np.ndarray
            or arr.shape != shape
            or arr.dtype != dtype
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"Invalid {name}")

    for i, relation in enumerate(z.tolist()):
        pair = o[i].tolist()
        for side in (0, 1):
            for route in range(6):
                early = _exit(route, pair[side], pair[1 - side], relation)
                if exitmask[route, i, side] != (early is not None):
                    raise ValueError(
                        f"Incorrect exit at pair {i}, side {side}, route {route}"
                    )
                for method in (0, 1):
                    expected = full[method, i, side] > 0 if early is None else early
                    if pred[method, route, i, side] != expected:
                        raise ValueError(
                            f"Incorrect prediction at pair {i}, side {side}, route {route}, method {method}"
                        )
    return True
