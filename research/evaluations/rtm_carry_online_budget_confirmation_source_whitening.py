"""R5663. Estimate three whitened directions from matched histories only."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_direction as direction
import rtm_carry_online_budget_confirmation_source_state_ridge as ridge

DIM = 3
THRESHOLD = 1e-10


def _project(x):
    # Exclude constant sample columns exactly, even when averaging a repeated
    # nonbinary fraction would give a small nonzero standard deviation.
    constant = (x == x[:, :1]).all(1)
    x = np.where(constant[:, None, :], 0.0, x)
    mean = x.mean(1)
    scale = np.maximum(x.std(axis=1, ddof=0), ridge.FLOOR)
    standardized = (x - mean[:, None, :]) / scale[:, None, :]
    covariance = standardized.transpose(0, 2, 1) @ standardized / x.shape[1]
    if not np.isfinite(covariance).all():
        raise ArithmeticError("Nonfinite feature covariance")
    values, vectors = np.linalg.eigh(covariance)
    if not (values >= -1e-12).all():
        raise ArithmeticError("Invalid covariance spectrum")
    eigenvalues = np.maximum(values[:, ::-1], 0.0)
    axes = vectors[:, :, ::-1][:, :, :DIM].copy()
    axes[constant] = 0
    # Orient by the largest absolute loading in standardized coordinates.
    pivots = np.abs(axes).argmax(axis=1, keepdims=True)
    signs = np.sign(np.take_along_axis(axes, pivots, axis=1))
    sizes = eigenvalues[:, None, :DIM]
    axes = np.divide(
        axes * signs,
        np.sqrt(DIM * sizes),
        out=np.zeros_like(axes),
        where=sizes > THRESHOLD,
    )
    linear = axes / scale[:, :, None]
    offset = -mean[:, None, :] @ linear
    projection = np.concatenate((linear, offset), axis=1)
    return standardized @ axes, projection, eigenvalues


def fit(features, pairs, fitted):
    """Return original-coordinate readouts, affine projections and spectra.

    Append a column of ones to features before applying a projection. Missing
    directions have zero loadings and zero offset. The readout is unclipped for
    use with state_ridge.predict.
    """
    features = ridge._matrix(features, (direction.ROWS, ridge.WIDTH))
    rows, z = direction._responses(pairs, fitted)
    design, projection, eigenvalues = _project(features[rows])
    target = z - z.mean(1, keepdims=True)
    target[(z == z[:, :1]).all(1)] = 0
    xt = design.transpose(0, 2, 1)
    gram = xt @ design + ridge.PENALTY * np.eye(DIM)
    weights = np.linalg.solve(gram, xt @ target[..., None])
    theta = (projection @ weights)[..., 0]
    theta[:, -1] += 0.5
    if not np.isfinite(theta).all() or not np.isfinite(projection).all():
        raise ArithmeticError("Nonfinite projected readout")
    return theta, projection, eigenvalues
