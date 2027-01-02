"""Certify the language-specific logistic estimators without fitting them again."""

import numpy as np


def _validate(features, shape, params):
    if (
        features.shape != shape
        or features.dtype != np.float64
        or not np.isfinite(features).all()
    ):
        raise ValueError("Expected finite FP64 detector features")
    for name in ("loc", "sd", "w", "bias"):
        a = params[name]
        expected = (2, 2) if name == "bias" else (2, 2, 5)
        if a.shape != expected or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f"Invalid logistic parameter {name}")
    if (params["sd"] <= 0).any():
        raise ValueError("Standard deviations must be positive")


def check(features, y, params):
    """Return the largest absolute derivative per model and language."""
    _validate(features, (2, 5, 64, 4, 5), params)
    if y.shape != (5, 64, 4) or y.dtype != np.bool_:
        raise ValueError("Expected paired Boolean training labels")
    errors = np.empty((2, 2))
    for model, lang in np.ndindex(2, 2):
        rows = features[model, :, lang::2].reshape(-1, 5)
        target = y[:, lang::2].ravel()
        loc = rows.mean(axis=0)
        sd = np.sqrt(np.square(rows - loc).mean(axis=0))
        sd[sd < 1e-9] = 1.0
        for key, value in (("loc", loc), ("sd", sd)):
            np.testing.assert_allclose(
                params[key][model, lang], value, rtol=0, atol=1e-8, equal_nan=False
            )

        design = (rows - loc) / sd
        w = params["w"][model, lang]
        z = design @ w + params["bias"][model, lang]
        # For t in {-1,+1}, d log(1+exp(-t*z))/dz = -t/(1+exp(t*z)).
        sign = np.where(target, 1.0, -1.0)
        residual = -sign * np.exp(-np.logaddexp(0.0, sign * z))
        # The loss is summed over rows. The intercept is unregularized.
        gradient = np.append(design.T @ residual + 10 * w, residual.sum())
        np.testing.assert_allclose(gradient, 0.0, atol=1e-8, rtol=0, equal_nan=False)
        errors[model, lang] = np.max(np.abs(gradient))
    return errors


def apply(features, params):
    """Evaluate P(y=1) with bilingual rows aligned to every edge of each item."""
    _validate(features, (2, 64, 4, 5), params)
    rows = np.arange(64) % 2
    loc, sd, w = (params[k][:, rows, None, :] for k in ("loc", "sd", "w"))
    z = np.sum(((features - loc) / sd) * w, axis=-1) + params["bias"][:, rows, None]
    # Avoid overflow for highly confident negative logits.
    return np.exp(-np.logaddexp(0.0, -z)).reshape(2, 16, 16)
