"""Independent row-wise audit of retaining one of two source answers."""

import numpy as np


def verify(z, probe, full, chosen, pred, yes):
    """Check all four routes, both methods and the skipped-pair hit identity."""
    if type(z) is not np.ndarray or z.ndim != 1 or not len(z):
        raise ValueError("Expected a nonempty relation vector")
    n = len(z)
    for array, shape, dtype, name in (
        (z, (n,), np.float64, "relation"),
        (probe, (n, 2), np.float32, "probe"),
        (full, (2, n, 2), np.float32, "margins"),
        (chosen, (4, n), np.int8, "routes"),
        (pred, (2, 4, n, 2), np.bool_, "predictions"),
        (yes, (n, 2), np.bool_, "answers"),
    ):
        if (
            type(array) is not np.ndarray
            or array.shape != shape
            or array.dtype != dtype
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid {name}")

    for i, score in enumerate(z.tolist()):
        a, b = map(abs, probe[i].tolist())
        if abs(score) < 0.25 or a == b:
            routes = (-1, -1, -1, -1)
        elif a > b:
            routes = (0, 1, 0, 1)
        else:
            routes = (1, 0, 0, 1)
        different = score > 0
        truth = yes[i].tolist()
        relation_right = different == (truth[0] != truth[1])
        for route, kept in enumerate(routes):
            if chosen[route, i] != kept:
                raise ValueError(
                    f"Incorrect retained source at pair {i}, route {route}"
                )
            for method in (0, 1):
                expected = [x > 0 for x in full[method, i].tolist()]
                if kept != -1:
                    expected[1 - kept] = expected[kept] != different
                observed = pred[method, route, i].tolist()
                if observed != expected:
                    raise ValueError(
                        f"Incorrect predictions at pair {i}, route {route}, method {method}"
                    )
                if kept != -1:
                    hits = sum(x == y for x, y in zip(observed, truth, strict=True))
                    required = (
                        2 * int(expected[kept] == truth[kept]) if relation_right else 1
                    )
                    if hits != required:
                        raise ValueError(f"Inconsistent hit count for pair {i}")
    return True
