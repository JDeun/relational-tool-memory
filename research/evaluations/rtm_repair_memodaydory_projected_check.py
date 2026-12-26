"""Independent replay of normalized endpoint scores after a paired write."""

import numpy as np


def verify(h, theta, z, values):
    """Form each hidden edit explicitly and return the maximum score error."""
    if type(h) is not np.ndarray or h.ndim != 3 or not h.size:
        raise ValueError("Expected nonempty paired hidden states")
    n, _, d = h.shape
    for arr, shape, dtype, name in (
        (h, (n, 2, d), np.float32, "hidden states"),
        (theta, (d + 1,), np.float32, "orientation coefficient"),
        (z, (n,), np.float64, "relation"),
        (values, (3, n, 2), np.float64, "scores"),
    ):
        if (
            type(arr) is not np.ndarray
            or arr.shape != shape
            or arr.dtype != dtype
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"Invalid {name}")

    weight = theta.astype(np.float64)
    largest = 0.0
    for i, relation in enumerate(z.tolist()):
        a, b = h[i].astype(np.float64)
        half = (a - b) / 2
        cap = 0.05 * min(np.linalg.norm(a), np.linalg.norm(b))
        clipped = half * min(1.0, cap / max(np.linalg.norm(half), 1e-30))
        signed = max(-1.0, min(1.0, relation)) if abs(relation) >= 0.25 else 0.0
        for mode, gate in enumerate((0.0, signed, -signed)):
            delta = gate * clipped
            for side, vector in enumerate((a + delta, b - delta)):
                unit = vector / max(np.linalg.norm(vector), 1e-12)
                expected = float(np.dot(unit, weight[:-1]) + weight[-1])
                measured = float(values[mode, i, side])
                error = abs(measured - expected)
                # Absolute agreement alone would accept threshold crossings.
                if (
                    error > 2e-11 + 2e-11 * abs(expected)
                    or (measured > 0) != (expected > 0)
                    or (abs(measured) >= 0.25) != (abs(expected) >= 0.25)
                ):
                    raise ValueError(
                        f"Incorrect score at pair {i}, mode {mode}, side {side}"
                    )
                largest = max(largest, error)
    return largest
