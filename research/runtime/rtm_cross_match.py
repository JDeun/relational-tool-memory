"""Compare two possible experience–relation assignments on a complete 2 x 2 grid."""

import numpy as np

NAMES = (
    "hidden",
    "preMLP",
    "coefficients",
    "write",
    "bit",
    "bilinear",
    "normalized",
    "off",
    "causeOnly",
    "relationOnly",
)
DIMS = (16, 16, 16, 16, 3, 24, 48, 1, 3, 8)
PENALTY = 0.001


def contrast(grid):
    if grid.shape[-3:-1] != (2, 2) or not np.isfinite(grid).all():
        raise ValueError("Invalid crossed cells")
    return (
        (grid[..., 0, 0, :] - grid[..., 1, 0, :])
        - (grid[..., 0, 1, :] - grid[..., 1, 1, :])
    ) * 0.5


def direct(x):
    if x.shape[-3:] != (2, 2, 16) or not np.isfinite(x).all():
        raise ValueError("Experience–relation cells required")
    c, r = np.tanh(x[..., 4:7]), np.tanh(x[..., 8:])
    if not np.array_equal(c[..., 0, :], c[..., 1, :]) or not np.array_equal(
        r[..., 0, :, :], r[..., 1, :, :]
    ):
        raise ValueError("Crossing changed a record")
    cross = contrast((c[..., None] * r[..., None, :]).reshape(*c.shape[:-1], 24))
    d = c[..., 0, 0, :] - c[..., 1, 0, :]
    t = r[..., 0, 0, :] - r[..., 0, 1, :]
    np.testing.assert_allclose(
        cross.reshape(*cross.shape[:-1], 3, 8),
        0.5 * d[..., None] * t[..., None, :],
        atol=1e-14,
        rtol=0,
    )
    norm = np.linalg.norm(cross, axis=-1, keepdims=True)
    unit = np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 1e-12)
    return (
        cross[..., 1::8],
        cross,
        np.concatenate((cross, unit), -1),
        np.zeros_like(norm),
        contrast(c),
        contrast(r),
    )


def balance(history):
    h, inverse, counts = np.unique(history, return_inverse=True, return_counts=True)
    if history.ndim != 1 or not len(h):
        raise ValueError("No eligible histories")
    inverse = inverse.ravel()
    weights = 1.0 / counts[inverse]
    np.testing.assert_allclose(
        np.bincount(inverse, weights=weights), 1, atol=1e-12, rtol=0
    )
    return h, inverse, weights


def moments(x, w):
    if (
        x.ndim != 4
        or x.shape[2] != len(w)
        or not np.isfinite(x).all()
        or (w <= 0).any()
    ):
        raise ValueError("Missing balanced training rows")
    flat = x.reshape(-1, x.shape[-1])
    weighted = (x * w[None, None, :, None]).reshape(flat.shape) / (
        x.shape[0] * x.shape[1]
    )
    return np.column_stack((weighted.T @ flat, 0.5 * weighted.sum(0)))


def solve(panels, excluded):
    if len(panels) != 4 or excluded not in range(4):
        raise ValueError("Exclude an entire training panel")
    a = sum(p for i, p in enumerate(panels) if i != excluded)
    if a.ndim != 2 or a.shape[1] != len(a) + 1 or not np.isfinite(a).all():
        raise ValueError("Invalid fold")
    gram = a[:, :-1]
    if not np.any(gram):
        if a[:, -1].any():
            raise ValueError("Nonzero target at zero information")
        return np.zeros(len(a))
    scale = PENALTY * np.trace(gram) / len(gram)
    reg = gram + scale * np.eye(len(gram))
    b = np.linalg.solve(reg, a[:, -1])
    np.testing.assert_allclose(reg @ b, a[:, -1], atol=1e-10, rtol=1e-10)
    return b


def score(x, b):
    if (
        b.shape != (x.shape[-1],)
        or not np.isfinite(x).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid selector")
    first = np.clip(0.5 + x @ b, 0, 1)
    second = np.clip(0.5 + (-x) @ b, 0, 1)
    err = float(np.abs(first + second - 1).max())
    if err >= 1e-12:
        raise ValueError("Order discrepancy")
    loss = ((1 - first) ** 2 + second**2) * 0.5
    acc = (
        (first > 0.5).astype(float)
        + (second < 0.5).astype(float)
        + 0.5 * (first == 0.5)
        + 0.5 * (second == 0.5)
    ) * 0.5
    tie = ((first == 0.5).astype(float) + (second == 0.5).astype(float)) * 0.5
    return np.stack((loss, acc, tie), -1), err
