"""Independent primal-dual certificate for a radius-constrained Dory writer."""

import numpy as np


def certificate(x, a, target, radius, coef, normal):
    """Bound the distance of the stored writer to the constrained optimum.

    The supplied row coefficients represent W = X.T @ coef. The unconstrained
    dual variable for each ball uses the convention normal · (XW - v).
    """
    arrays = tuple(np.asarray(z) for z in (x, a, target, radius, coef, normal))
    x, a, target, radius, coef, normal = arrays
    if (
        any(z.dtype != np.float64 or not np.isfinite(z).all() for z in arrays)
        or x.ndim != 2
        or min(x.shape) < 1
        or a.ndim != 2
        or a.shape[0] != len(x)
        or a.shape[1] < 1
        or target.shape != (len(x),)
        or radius.shape != target.shape
        or (radius < 0).any()
        or coef.shape != a.shape
        or normal.shape != a.shape
    ):
        raise ValueError("Invalid FP64 writer certificate inputs")

    lam = 0.1
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        w = x.T @ coef
        moves = x @ w
        norms = np.linalg.norm(moves, axis=1)
        violation = float(max(0.0, np.max(norms - radius)))
        if violation > 1e-10:
            raise ValueError("Stored writer exceeds its row budget")
        raw = target - (a * moves).sum(1)
        alpha = np.maximum(raw, 0)

        # Even a tiny roundoff excess cannot certify a feasible primal upper
        # bound. Scale only the witness and include its distance to stored W.
        factor = 1.0
        if violation:
            outside = norms > radius
            factor = np.nextafter(np.min(radius[outside] / norms[outside]), 0.0)
        feasible = factor * w
        v = factor * moves
        residual = target - (a * v).sum(1)
        active = np.maximum(residual, 0)
        primal = (lam * np.square(feasible).sum() + active @ active) / 2

        # Minimize the Lagrangian over the full parameter matrix. A ball's
        # support function is its radius times the Euclidean dual norm.
        dual_w = x.T @ (alpha[:, None] * a - normal) / lam
        support = radius * np.linalg.norm(normal, axis=1)
        lower = (
            target @ alpha
            - (alpha @ alpha) / 2
            - support.sum()
            - lam * np.square(dual_w).sum() / 2
        )
        # Independent decomposition retains small stationarity, hinge and
        # complementarity errors that may cancel in primal minus dual.
        gap = (
            lam * np.square(feasible - dual_w).sum() / 2
            + np.square(alpha - active).sum() / 2
            + alpha @ np.maximum(-residual, 0)
            + np.maximum(support - (normal * v).sum(1), 0).sum()
        )
        scale = max(1.0, primal)
        if (
            not np.isfinite([primal, lower, gap]).all()
            or abs((primal - lower) - gap) > 1e-10 * scale
        ):
            raise ArithmeticError("Inconsistent primal and dual values")
        gap = max(gap, primal - lower)
        # Do not report a dual value above the primal from cancellation.
        lower = min(lower, primal - gap)
        relative = gap / scale
        if relative > 1e-8:
            raise ArithmeticError("Writer gap exceeds the accuracy threshold")
        distance = np.sqrt(2 * gap / lam) + (1 - factor) * np.linalg.norm(w)

    return {
        "gap": float(gap),
        "relative": float(relative),
        "maxViolation": violation,
        "objective": float(primal),
        "lower": float(lower),
        "parameterError": float(distance),
    }
