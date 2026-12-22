"""R8131. Infer shared reporting behavior from calibration records alone."""

import numpy as np
from rtm_repair_memodriftprobe_filter import _BITS, _TOL, _map


def _binary(values, width):
    x = np.asarray(values)
    if (
        x.shape != (1024, 8, width)
        or x.dtype.kind not in "iu"
        or not np.isin(x, (0, 1)).all()
    ):
        raise ValueError(f"Expected binary integer records of shape (1024, 8, {width})")
    return x.astype(np.int64, copy=False)


def _rates(flags):
    return np.where(flags[..., None] == np.arange(2), 1 / 16, 7 / 16)


def _calibrate(flag, errors):
    # Each row has four or eight original comparisons and a fair orientation prior.
    rates = _rates(flag)
    likelihood = np.where(errors[..., None], rates, 1 - rates).prod(axis=2)
    individual = likelihood[..., 1] / likelihood.sum(axis=-1)
    # A single orientation for all reporters requires integrating after
    # multiplication. Independent orientations integrate before multiplication.
    pooled = likelihood.prod(axis=1)
    shared = pooled[:, 1] / pooled.sum(axis=1)
    together = pooled.mean(axis=1)
    separate = likelihood.mean(axis=2).prod(axis=1)
    common = together / (together + separate)
    belief = np.empty((1024, 8, 6), np.float64)
    belief[..., 0] = (
        common[:, None] * shared[:, None] + (1 - common[:, None]) * individual
    )
    belief[..., 1] = individual
    belief[..., 2] = shared[:, None]
    belief[..., 3] = np.where(common[:, None] > 0.5 + _TOL, shared[:, None], individual)
    belief[..., 4] = 0.5
    belief[..., 5] = 0.0
    return common, belief


def _posterior(current, obs, belief):
    # Both reports from the same reporter use a single orientation. Multiply
    # their likelihoods first, then average over the orientation posterior.
    rates = _rates(current)[..., None]
    mismatch = obs[..., None] != _BITS
    likelihood = np.where(mismatch[..., None, :], rates, 1 - rates).prod(axis=2)
    p = belief[..., None]
    evidence = (1 - p) * likelihood[:, :, 0, None, :] + p * likelihood[:, :, 1, None, :]
    # Independent per-service change probability 1/4, high bit first.
    mass = evidence * np.array([9.0, 3.0, 3.0, 1.0])
    return mass / mass.sum(axis=-1, keepdims=True)


def infer(flag, errors, current, obs, reveal):
    """Commit all one-service choices before obtaining any true change bit."""
    width = np.shape(flag)[-1] if np.ndim(flag) == 3 else None
    if width not in (4, 8):
        raise ValueError("Expected four or eight calibration reports")
    common, belief = _calibrate(_binary(flag, width), _binary(errors, width))
    posterior = _posterior(_binary(current, 2), _binary(obs, 2), belief)
    pre = _map(posterior)
    value = np.stack(
        [
            posterior[..., bit == 0].max(-1) + posterior[..., bit == 1].max(-1)
            for bit in _BITS
        ],
        axis=-1,
    )
    choice = _map(value)
    review = _binary(reveal(choice.copy()), 6)
    updated = np.where(_BITS[choice] == review[..., None], posterior, 0.0)
    paths = _map(updated / updated.sum(axis=-1, keepdims=True))
    return {
        "common": common,
        "belief": belief,
        "posterior": posterior,
        "pre": pre,
        "choice": choice,
        "review": review,
        "paths": paths,
    }
