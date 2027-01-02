"""Constrained linear correction with rowwise write limits, in feature Gram space."""

import numpy as np

LAMBDA = 0.1


def solve(gram, a, target, radius):
    """Solve the shared map with separate copies for the hinge and the ball.

    With design F the returned map is W=F.T@coef. The second result is the
    dual for the ball copy. All state is sized by the number of training rows.
    """
    k, d, t, r = (np.asarray(x, dtype=np.float64) for x in (gram, a, target, radius))
    if (
        d.ndim != 2
        or min(d.shape) < 1
        or k.shape != (len(d), len(d))
        or t.shape != (len(d),)
        or r.shape != t.shape
        or (r <= 0).any()
        or not all(np.isfinite(x).all() for x in (k, d, t, r))
        or not np.allclose(k, k.T, rtol=1e-12, atol=1e-12)
    ):
        raise ValueError(
            "Expected finite row gradients, positive limits and a symmetric Gram matrix"
        )
    ev = np.linalg.eigvalsh(k)
    if ev[0] < -1e-11 * max(1.0, ev[-1]):
        raise ValueError("Expected a positive semidefinite Gram matrix")
    rho = 4.0
    state = np.linalg.solve(k + np.eye(len(d)) * (LAMBDA / (2 * rho)), np.eye(len(d)))
    den = rho + (d * d).sum(1)
    z = v = u = b = np.zeros_like(d)
    tol = 2e-11 * max(1.0, abs(t).max())
    for turn in range(1, 40001):
        # Scaled dual variables u (hinge) and b (ball) for two copies of FW.
        coef = state @ ((z + v - u - b) * 0.5)
        w = k @ coef
        az = w + u
        zv = w + b
        z = az + d * (np.maximum(0, t - (az * d).sum(1)) / den)[:, None]
        v = (
            zv
            * np.minimum(1, r / np.maximum(np.linalg.norm(zv, axis=1), 1e-30))[:, None]
        )
        u = az - z
        b = zv - v
        # In these coordinates stationarity is lambda*C + rho*(u+b)=0.
        if (
            turn % 8 == 0
            and max(
                abs(z - w).max(),
                abs(v - w).max(),
                abs(LAMBDA * coef + rho * (u + b)).max(),
            )
            <= tol
        ):
            # Uniform scaling leaves a small safety margin on active rows.
            factor = max(
                1.0, float((np.linalg.norm(w, axis=1) / r).max()) * (1 + 1e-12)
            )
            return coef / factor, rho * b, turn
    raise ArithmeticError("Constrained correction did not converge")
