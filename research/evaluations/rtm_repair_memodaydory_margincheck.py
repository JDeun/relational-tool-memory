"""Independent first-order optimality check for frozen ridge and margin fits."""

import numpy as np


def _directions(jac, basis):
    """Verify the leading subspace without fixing the singular vectors' signs."""
    gram_error = float(np.max(np.abs(basis @ basis.T - np.eye(4))))
    _, sigma, right = np.linalg.svd(jac, full_matrices=False)
    eps = np.finfo(float).eps
    if sigma[3] <= eps * max(jac.shape) * sigma[0]:
        raise ValueError("Insufficient gradient rank")
    # Computing the basis via a Gram matrix squares the condition number.
    # Permit extra normalization error only in poorly resolved directions.
    tolerance = min(0.01, max(2e-5, 8 * eps * (sigma[0] / sigma[3]) ** 2))
    if gram_error > tolerance:
        raise ValueError("Writer directions are not orthonormal")
    if np.linalg.norm(basis - (basis @ right.T) @ right) > 2e-5:
        raise ValueError("Writer directions lie outside the gradient span")
    q = np.linalg.qr(basis.T, mode="reduced")[0]
    coords = q.T @ basis.T
    distortion = np.linalg.norm((jac @ q) @ (coords @ coords.T - np.eye(4)))
    if distortion > 2e-5 * sigma[0]:
        raise ValueError("Writer normalization distorts resolved gradients")
    energy = sigma[:4] @ sigma[:4]
    deficit = abs(energy - np.square(jac @ q).sum()) / energy
    if deficit > 1e-10:
        raise ValueError("Writer does not capture the leading gradient energy")
    # Even a low-energy fourth direction must be represented if resolvable.
    # At a repeated boundary singular value only the energy is identifiable.
    tail = sigma[4] if len(sigma) > 4 else 0.0
    gap = (sigma[3] ** 2 - tail**2) / sigma[0] ** 2
    missed = np.linalg.norm(right[:4] - (right[:4] @ q) @ q.T)
    if gap > 0 and missed > 2e-5 + 1e-12 / gap:
        raise ValueError("Writer span misses a resolved gradient direction")
    return gram_error, float(deficit)


def check(features, base, y, gradient, w, basis, loss):
    """Check the fitted coefficients with a componentwise FP32 rounding bound.

    With a validated basis the objective is strictly convex. Its gradient is
    zero at the unique optimum, including at a squared-hinge boundary.
    """
    if loss not in ("ridge", "margin") or features.ndim != 2:
        raise ValueError("Expected a ridge or margin fit on a feature matrix")
    n, p = features.shape
    rank = 1 if gradient is None else 4
    if gradient is not None and (
        gradient.ndim != 2 or gradient.shape[0] != n or min(gradient.shape) < 4
    ):
        raise ValueError("Invalid training gradients")
    if (
        not n
        or not p
        or base.shape != (n,)
        or y.shape != (n,)
        or not np.isin(y, (0, 1)).all()
        or w.shape != (p, rank)
        or basis.shape != (rank, 1 if gradient is None else gradient.shape[1])
        or w.dtype != np.float32
        or basis.dtype != np.float32
    ):
        raise ValueError("Invalid training rows or FP32 fit layout")
    x, b, labels, coef, v = (
        np.asarray(t, dtype=np.float64) for t in (features, base, y, w, basis)
    )
    if not all(np.isfinite(t).all() for t in (x, b, labels, coef, v)):
        raise ValueError("Nonfinite fit")
    # Relative rounding to nearest, expressed against the *stored* value.
    unit = 1.0 / (2**24 - 1)
    if gradient is None:
        if v.item() != 1:
            raise ValueError("Expected identity scalar basis")
        g = np.ones((n, 1))
        dg = np.zeros_like(g)
        orthogonal = deficit = 0.0
    else:
        jac = np.asarray(gradient, dtype=np.float64)
        if not np.isfinite(jac).all():
            raise ValueError("Nonfinite training gradient")
        orthogonal, deficit = _directions(jac, v)
        g = jac @ v.T
        dg = unit * (abs(jac) @ abs(v).T)

    strength = 0.1 * np.square(g).sum() / n
    fitted = x @ coef
    sign = 2 * labels - 1
    margin = sign * (b + (fitted * g).sum(1)) - 2
    residual = sign * (margin if loss == "ridge" else np.minimum(margin, 0))
    stationarity = strength * coef + x.T @ (residual[:, None] * g)

    # Propagate the coefficient and basis rounding through the score, penalty,
    # and gradient. Both residual maps are 1-Lipschitz, even if rounding moves
    # a row between the active and inactive sets of the margin objective.
    dw = unit * abs(coef)
    df = abs(x) @ dw
    dr = (df * abs(g) + (abs(fitted) + df) * dg).sum(1, keepdims=True)
    dl = 0.1 * ((2 * abs(g) + dg) * dg).sum() / n
    allowance = (
        (strength + dl) * dw
        + dl * abs(coef)
        + abs(x).T @ (dr * abs(g) + (abs(residual[:, None]) + dr) * dg)
    )
    # Allow a smaller relative floor for solver arithmetic before FP32 storage.
    scale = strength * np.linalg.norm(coef) + np.linalg.norm(
        abs(x).T @ ((abs(b) + 2)[:, None] * abs(g))
    )
    excess = np.linalg.norm(np.maximum(abs(stationarity) - allowance, 0))
    if (
        not np.isfinite([strength, scale, excess]).all()
        or strength <= 0
        or excess > 1e-9 * scale
    ):
        raise ValueError("Fit violates the objective's stationarity condition")
    return {
        "verified": True,
        "kkt": float(np.linalg.norm(stationarity)),
        "kktBound": float(np.linalg.norm(allowance) + 1e-9 * scale),
        "orthogonality": orthogonal,
        "energyDeficit": deficit,
    }
