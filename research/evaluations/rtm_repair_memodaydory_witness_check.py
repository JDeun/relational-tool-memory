"""Independent scalar replay of three witness-based source retention rules."""

import numpy as np


def _routes(score, orientation, margins):
    left, right = margins
    if abs(score) < 0.25 or abs(left) == abs(right):
        return -1, -1, -1
    keep = 0 if abs(left) > abs(right) else 1
    different = score > 0
    probe_agrees = ((left > 0) != (right > 0)) == different
    # The third route checks two endpoint predictions independently of
    # whether the probe's weaker endpoint agrees with the relation.
    a, b = orientation
    supported = (
        abs(a) >= 0.25
        and abs(b) >= 0.25
        and ((a > 0) != (b > 0)) == different
        and (orientation[keep] > 0) == (margins[keep] > 0)
    )
    return keep, keep if probe_agrees else -1, keep if supported else -1


def verify(z, orient, probe, full, chosen, pred, yes):
    """Check both full methods, retained sides, recovered signs and pair hits."""
    if type(z) is not np.ndarray or z.ndim != 1 or not len(z):
        raise ValueError("Expected a nonempty relation vector")
    n = len(z)
    for arr, shape, dtype, name in (
        (z, (n,), np.float64, "relation"),
        (orient, (n, 2), np.float64, "orientation"),
        (probe, (n, 2), np.float32, "probe"),
        (full, (2, n, 2), np.float32, "margins"),
        (chosen, (3, n), np.int8, "routes"),
        (pred, (2, 3, n, 2), np.bool_, "predictions"),
        (yes, (n, 2), np.bool_, "answers"),
    ):
        if (
            type(arr) is not np.ndarray
            or arr.shape != shape
            or arr.dtype != dtype
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"Invalid {name}")

    for i, score in enumerate(z.tolist()):
        routes = _routes(score, orient[i].tolist(), probe[i].tolist())
        truth = yes[i].tolist()
        different = score > 0
        relation_right = (truth[0] != truth[1]) == different
        for r, keep in enumerate(routes):
            if chosen[r, i] != keep:
                raise ValueError(f"Incorrect retained source at pair {i}, route {r}")
            for m in range(2):
                expected = [v > 0 for v in full[m, i].tolist()]
                if keep != -1:
                    expected[1 - keep] = expected[keep] ^ different
                observed = pred[m, r, i].tolist()
                if observed != expected:
                    raise ValueError(
                        f"Incorrect answers at pair {i}, route {r}, method {m}"
                    )
                if keep != -1:
                    hits = sum(a == b for a, b in zip(observed, truth, strict=True))
                    required = (
                        2 * int(expected[keep] == truth[keep]) if relation_right else 1
                    )
                    if hits != required:
                        raise ValueError(f"Inconsistent hit count at pair {i}")
    return True
