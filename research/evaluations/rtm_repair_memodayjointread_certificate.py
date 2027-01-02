"""R9436. Reconstruct paired features and certify all five primal objectives."""

import numpy as np
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_certificate import _check


def _features(train, combined, lang, weights):
    """Form the two feature halves independently for one language at a time."""
    width = train["x"].shape[-1]
    shape = (9, 128, width)
    x = train["x"][:, lang::2].astype(np.float64).reshape(2, -1)
    z = train["z"][:, lang::2].astype(np.float64).reshape(2, -1)
    mean = (weights @ x).reshape(shape)

    def paired(other):
        return np.concatenate((mean, other), axis=-1)

    def residual(i):
        return combined[i, :, lang::2].astype(np.float64).reshape(shape) - mean

    yield "insidePair", paired(residual(0))
    yield "blockPair", paired((weights @ z).reshape(shape) - mean)
    yield "productPair", paired(residual(1))
    yield "duplicate", paired(mean)
    distance = weights.prod(axis=1)[:, None] * np.abs(x[0] - x[1])
    yield "distance", paired(distance.reshape(shape))


def certify(train, combined, heads, index):
    """Return the worst coefficient or intercept residual across both languages."""
    width = train["x"].shape[-1]
    for states, shape in (
        (train["x"], (2, 64, 4, width)),
        (train["z"], (2, 64, 4, width)),
        (combined, (2, 9, 64, 4, width)),
    ):
        if (
            not width
            or states.shape != shape
            or states.dtype != np.float32
            or not np.isfinite(states).all()
        ):
            raise ValueError("Expected finite FP32 training states")

    facts = 2.0 * _labels(index, 926701) - 1.0
    steps = np.arange(9, dtype=np.float64)
    weights = np.column_stack((steps, 8 - steps)) / 8
    worst = 0.0
    for lang in (0, 1):
        target = (weights @ facts[lang::2].reshape(128, 2).T).ravel()
        for name, states in _features(train, combined, lang, weights):
            # The primal checker uses the full concatenated width for the ridge
            # penalty and checks the unpenalized intercept independently.
            worst = max(worst, _check(heads, name, lang, states, target))
    return worst
