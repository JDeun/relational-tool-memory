"""R5727. Independent enumeration of four latent states and three noisy matches."""

from numbers import Real

import numpy as np

_PATHS = np.array(list(np.ndindex(2, 2, 2, 2)), dtype=bool)
_SWITCHES = _PATHS[:, :-1] != _PATHS[:, 1:]
_PATTERNS = np.array(list(np.ndindex(2, 2, 2)), dtype=bool)


def audit(d, e, kappa):
    """Return P(pattern) and P(coupled at event four | pattern), both [N,8].

    Each record has corruption probability e at its observation and a gap d
    *after* that observation. Columns are lexicographic, with one for a match.
    """
    d, e = np.asarray(d), np.asarray(e)
    if (
        d.ndim != 2
        or d.shape[1] != 3
        or not len(d)
        or e.shape != d.shape
        or d.dtype.kind not in "iuf"
        or e.dtype.kind not in "iuf"
        or not np.isfinite(d).all()
        or (d < 0).any()
        or not ((e >= 0) & (e <= 1)).all()
    ):
        raise ValueError(
            "Expected [N,3] finite nonnegative gaps and error probabilities"
        )
    if not isinstance(kappa, Real) or isinstance(kappa, bool) or not 0 <= kappa <= 1:
        raise ValueError("Expected a switching coefficient in [0,1]")
    d, e = d.astype(float, copy=False), e.astype(float, copy=False)
    with np.errstate(over="ignore"):
        switch = -0.5 * np.expm1(-2 * float(kappa) * d)
    # All 16 complete path probabilities, before any observations.
    prior = np.full((len(d), 16), 0.5)
    for t in range(3):
        q = switch[:, t, None]
        prior *= np.where(_SWITCHES[:, t], q, 1 - q)

    # Paths differing only in their fourth state emit the same three records.
    # Reuse that likelihood across the pair, keeping final states separate.
    likelihood = np.ones((len(d), 8, 8))
    for t in range(3):
        error = e[:, t, None]
        coupled = np.where(_PATTERNS[:, t], 1 - error, error)
        likelihood *= np.where(_PATHS[::2, t, None], coupled[:, None, :], 0.5)
    joint = likelihood.transpose(0, 2, 1) @ prior.reshape(len(d), 8, 2)
    evidence = joint.sum(axis=2)
    # The all-independent path contributes positive mass to every pattern.
    if not (evidence > 0).all() or not np.allclose(
        evidence.sum(axis=1), 1, atol=1e-14, rtol=0
    ):
        raise ArithmeticError("Invalid probability mass over agreement patterns")
    return evidence, joint[:, :, 1] / evidence
