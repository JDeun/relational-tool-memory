"""Limited-data estimator for diagnostic reliability from two intervals and one event."""

from itertools import product

import numpy as np

ARMS = (
    "interaction",
    "both",
    "episode",
    "relation",
    "separate",
    "permuted",
    "product",
    "noWrite",
    "poly",
    "allEight",
    "recentFour",
    "ignore",
    "fixed",
)
CORNERS = (0, 1, 6, 7, 32, 33, 38, 39)


def states():
    return (
        2 * np.array(list(product(range(5), range(4), range(2)))) / np.array([4, 3, 1])
        - 1
    )


def encode(bits):
    b = np.asarray(bits)
    if b.shape[-1:] != (8,) or not np.isin(b, [0, 1]).all():
        raise ValueError("Expected eight match flags")
    return (b[..., :4].sum(-1, dtype=int) * 4 + b[..., 4:7].sum(-1, dtype=int)) * 2 + b[
        ..., 7
    ].astype(int)


def project(x):
    ref = x[:, CORNERS]
    inner = x @ ref.swapaxes(-1, -2)
    norm = (ref * ref).sum(-1)[:, None, :]
    return np.divide(inner, norm, out=np.zeros_like(inner), where=norm > 0)


def fit(kernel, counts, wins):
    n = len(counts)
    if (
        kernel.ndim != 2
        or kernel.shape[0] != kernel.shape[1]
        or n > len(kernel)
        or not ((wins >= 0) & (wins <= counts)).all()
        or not np.isfinite(kernel).all()
    ):
        raise ValueError("Inconsistent weighted ridge inputs")
    coeff = np.linalg.solve(
        counts[:, None] * kernel[:n, :n] + 10 * np.eye(n), wins - 0.5 * counts
    )
    return np.clip(0.5 + kernel[:, :n] @ coeff, 0.02, 0.98)


def writes(x):
    if x.shape[:3] != (8, 2, 2) or x.ndim != 4 or not np.isfinite(x).all():
        raise ValueError("Expected two errors under two orders per tool")
    center = x.mean((1, 2))
    mode = x[:, 1] - x[:, 0]
    axes = np.stack(
        [mode.mean(1), (x[:, :, 1] - x[:, :, 0]).mean(1), mode[:, 1] - mode[:, 0]],
        axis=1,
    )
    for j in range(3):
        for k in range(j):
            axes[:, j] -= (axes[:, j] * axes[:, k]).sum(1, keepdims=True) * axes[:, k]
        length = np.linalg.norm(axes[:, j], axis=1, keepdims=True)
        if (length < 1e-12).any():
            raise ArithmeticError("Degenerate local basis")
        axes[:, j] /= length
    np.testing.assert_allclose(
        axes @ axes.swapaxes(1, 2), np.tile(np.eye(3), (8, 1, 1)), rtol=0, atol=1e-10
    )
    axes *= 0.1 * np.linalg.norm(center, axis=1)[:, None, None]
    v = states()
    ep = v[None, :, 2:3] * axes[:, 0:1]
    rel = v[None, :, :2] @ axes[:, 1:]
    return center[:, None, :], ep, rel


def features(x, corners, permuted):
    _, ep, rel = writes(x)
    both, e, r, zero = corners
    interaction = (both - e) - (r - zero)
    bp, ep2, rp, zp = permuted
    arr = (
        interaction,
        both - zero,
        e - zero,
        r - zero,
        (e - zero) + (r - zero),
        (bp - ep2) - (rp - zp),
        ep * rel,
    )
    return np.stack([project(a) for a in arr])


def learn(calibration, projected):
    if calibration.shape != (4, 4096, 9) or projected.shape != (7, 8, 40, 8):
        raise ValueError("Unexpected training or memory dimensions")
    bins = encode(calibration[:, :, :8]) + 40 * np.arange(4)[:, None]
    counts = np.bincount(bins.ravel(), minlength=160)
    wins = np.bincount(
        bins.ravel(), weights=calibration[:, :, 8].ravel(), minlength=160
    )
    signs = np.tile(states(), (8, 1))
    base = np.exp(-0.5 * ((signs[:, None] - signs[None]) ** 2).sum(-1))
    kernels = [base + z @ z.T / 8 for z in projected.reshape(7, 320, 8)]
    fitted = [
        fit(k, counts, wins) for k in (*kernels, base, (1 + signs @ signs.T / 3) ** 2)
    ]
    a, b, c = ((1 + signs) * [2, 1.5, 0.5]).T
    p = np.stack(
        [
            *fitted,
            (1 + a + b + c) / 10,
            (1 + b + c) / 6,
            np.full(320, 0.5),
            np.full(320, 0.75),
        ]
    )
    if not np.isfinite(p).all() or not ((0 < p) & (p < 1)).all():
        raise ArithmeticError("Invalid reliability")
    return p.reshape(len(ARMS), 8, 40)
