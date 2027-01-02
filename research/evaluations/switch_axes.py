"""Label-free contrasts and interchange controls for two binary policies."""

import numpy as np


def _finite(x):
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("Expected finite activations or directions")
    return a


def axes(x):
    """Estimate separate unit main effects from [example, policy A, policy B, D].

    Each difference compares 1 against 0 within an example at a fixed value
    of the other policy. Average equally over examples and both values.
    No outcome labels enter the contrast. The two effects may overlap, and
    opposing conditional effects may cancel, leaving no usable direction.
    """
    x = _finite(x)
    if x.ndim != 4 or x.shape[1:3] != (2, 2) or not x.size:
        raise ValueError("Expected a nonempty [N, 2, 2, D] array")
    effects = np.stack(
        (
            (x[:, 1] - x[:, 0]).mean(axis=(0, 1)),
            (x[:, :, 1] - x[:, :, 0]).mean(axis=(0, 1)),
        )
    )
    norms = np.linalg.norm(effects, axis=1, keepdims=True)
    if np.any(norms < 1e-10) or not np.isfinite(norms).all():
        raise ValueError("A policy has an undefined or vanishing mean contrast")
    return effects / norms


def _basis(directions):
    a = _finite(directions)
    if a.ndim != 2 or a.shape[0] != 2 or not a.shape[1]:
        raise ValueError("Expected two direction rows [2, D]")
    _, singular, vh = np.linalg.svd(a, full_matrices=False)
    tol = max(a.shape) * np.finfo(np.float64).eps * singular[0]
    return vh[singular > tol]


def random_axes(axes, seed):
    """Draw two orthonormal controls in the complement of both learned effects.

    This controls for the number of candidate directions. It does not match
    the projected displacement on a particular source and destination pair.
    """
    basis = _basis(axes)
    d = basis.shape[1]
    if d < 5:
        raise ValueError("Random controls require D >= 5")
    samples = np.random.default_rng(seed).standard_normal((d, 2))
    residual = samples - basis.T @ (basis @ samples)
    q, _ = np.linalg.qr(residual, mode="reduced")
    return q.T


def _pair(dst, src):
    a, b = _finite(dst), _finite(src)
    if a.ndim != 2 or a.shape != b.shape or not a.shape[1]:
        raise ValueError("Expected matching [N, D] source and destination arrays")
    return a, b


def patch(dst, src, u):
    """Replace only the coordinate along unit vector u with its source value.

    If the two policy directions overlap, changing this coordinate can also
    shift the other policy's projection. Preservation is an empirical test.
    """
    a, b = _pair(dst, src)
    u = _finite(u)
    if u.shape != (a.shape[1],) or not np.isclose(np.linalg.norm(u), 1, rtol=1e-7):
        raise ValueError("Expected one unit direction [D]")
    return a + ((b - a) @ u)[:, None] * u


def joint(dst, src, axes):
    """Replace the whole policy span in one basis-independent projection.

    Sequential single patches are order-dependent for nonorthogonal axes.
    SVD counts a shared direction only once and leaves the complement intact.
    """
    a, b = _pair(dst, src)
    basis = _basis(axes)
    if basis.shape[1] != a.shape[1]:
        raise ValueError("Directions and activations must have the same width")
    return a + ((b - a) @ basis.T) @ basis
