"""R5603. Frozen linear probes and finite-world validity diagnostics.

Two-by-two tables index informative/placebo evaluation and initial/added
observation. The corrupted and restored records are intervention checks only.
"""

import numpy as np

PENALTY = 1e-4
SHAPE = (4, 4, 3, 16)


def _worlds(weights, labels, target, e, r, q):
    w, y, t, e, r, q = map(np.asarray, (weights, labels, target, e, r, q))
    if any(v.shape != (16,) or not np.isin(v, (0, 1)).all() for v in (y, e, r, q)):
        raise ValueError("Expected 16 binary worlds")
    if (
        w.shape != (4, 16)
        or not (w >= 0).all()
        or not np.allclose(w.sum(-1), 1, atol=1e-12, rtol=0)
        or t.shape != (4, 4, 16)
        or not ((t >= 0) & (t <= 1)).all()
    ):
        raise ValueError("Invalid world probabilities or validity posteriors")
    return w.astype(float), y.astype(float), t.astype(float), e, r, q


def _fit(x, weights, labels):
    # Each of two training laws, two observed stages and three orientations
    # contributes its own 16-world distribution at weight 1/12.
    rows = x[:2, :2].reshape(-1, x.shape[-1])
    w = np.broadcast_to(weights[:2, None, None, :], (2, 2, 3, 16)).ravel() / 12
    y = np.tile(labels, 12)
    mean = w @ rows
    constant = (rows == rows[0]).all(0)
    mean[constant] = rows[0, constant]
    centered = rows - mean
    scale = float(np.sqrt(w @ (centered**2).sum(-1))) if not constant.all() else 1.0
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training scale")
    design = np.column_stack((np.ones(len(rows)), centered / scale))
    gram = (design.T * w) @ design
    gram[1:, 1:] += PENALTY * np.eye(rows.shape[1])
    beta = np.linalg.solve(gram, design.T @ (w * y))
    gradient = design.T @ (w * (design @ beta - y))
    gradient[1:] += PENALTY * beta[1:]
    stationarity = float(2 * np.abs(gradient).max())
    if not stationarity < 1e-12:
        raise ArithmeticError("Unverified ridge solution")
    return mean, scale, beta, stationarity


def _collision(rows, weights, target):
    """E[Var(t | vector)] with orientation hidden and exact equality of vectors."""
    _, first, ids = np.unique(
        rows.reshape(48, -1), axis=0, return_index=True, return_inverse=True
    )
    ids = ids.ravel()
    w = np.tile(weights / 3, 3)
    t = np.tile(target, 3)
    # Center within each group to give exactly zero for identical posteriors.
    delta = t - t[first[ids]]
    mass = np.bincount(ids, w)
    sums = np.bincount(ids, w * delta)
    avg = np.divide(sums, mass, where=mass > 0, out=np.zeros_like(sums))
    return float(w @ (delta - avg[ids]) ** 2)


def score(x, weights, labels, target, e, r, q):
    """Fit on clean training records. Use the target posterior only for diagnostics."""
    x = np.asarray(x)
    if (
        x.shape[:-1] != SHAPE
        or not x.shape[-1]
        or x.dtype != np.float64
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "Expected finite FP64 features by law, stage, rotation and world"
        )
    weights, labels, target, _, _, _ = _worlds(weights, labels, target, e, r, q)
    mean, scale, beta, stationarity = _fit(x, weights, labels)

    def predict(values):
        return np.clip(beta[0] + ((values - mean) / scale) @ beta[1:], 0, 1)

    pred = predict(x)
    off = float(predict(np.zeros_like(mean)))
    collision = {}
    for name, dtype in (("fp64", np.float64), ("fp16", np.float16)):
        # The lower precision is a storage diagnostic, never a new fit.
        inputs = x[2:, :2].astype(dtype, copy=False)
        if not np.isfinite(inputs).all():
            raise ValueError("Nonfinite rounded feature")
        collision[name] = [
            [
                _collision(inputs[i, j], weights[i + 2], target[i + 2, j])
                for j in range(2)
            ]
            for i in range(2)
        ]
    return {
        "fit": {
            "mean": mean.tolist(),
            "scale": scale,
            "intercept": float(beta[0]),
            "coefficients": beta[1:].tolist(),
            "penalty": PENALTY,
            "stationarity": stationarity,
        },
        "pred": pred,
        "off": off,
        "collision": collision,
    }


def metrics(pred, weights, labels, target, e, r, q):
    """Evaluate probabilities. Flip rows are E=R≠Q and E≠R=Q respectively."""
    weights, y, target, e, r, q = _worlds(weights, labels, target, e, r, q)
    p = np.asarray(pred, dtype=float)
    if p.ndim == 0:
        p = np.broadcast_to(p, SHAPE)
    if p.shape != SHAPE or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected probabilities on every world and orientation")
    w = weights[2:, None, :]
    observed, truth = p[2:, :2], target[2:, :2]
    brier = (w * ((observed - y) ** 2).mean(2)).sum(-1)
    noise = (w * truth * (1 - truth)).sum(-1)
    excess = (w * ((observed - truth[:, :, None]) ** 2).mean(2)).sum(-1)
    error = float(np.abs(brier - noise - excess).max())
    if not error < 1e-12:
        raise ArithmeticError(
            "Forecast and observed-information decomposition disagree"
        )
    flips = []
    for mask in ((r == e) & (q != e), (r != e) & (q == e)):
        mass = weights[2] * mask
        if not mass.sum() > 0:
            raise ValueError("Missing informative conflict direction")
        flips.append((observed[0].mean(1) @ (mass / mass.sum())).tolist())
    return {
        "brier": brier.tolist(),
        "irreducible": noise.tolist(),
        "excess": excess.tolist(),
        "decompositionError": error,
        "flip": flips,
        "restoreError": float(abs(p[2:, 3] - p[2:, 1]).max()),
        "placeboError": float(abs(p[3, 1:] - p[3, :1]).max()),
        "corruptionChange": float(abs(p[2, 2] - p[2, 1]).max()),
    }
