"""R5790/91. Independent NumPy replay of the three conditional readouts."""

import numpy as np

TOL = 1e-8


def _array(data, name, shape, dtype=np.float64):
    value = np.asarray(data[name])
    if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
        raise ValueError(f"Invalid shape, type or values for {name}")
    return value


def _check(a, b, label):
    error = float(np.max(np.abs(a - b)))
    if not error <= TOL:
        raise ValueError(f"{label} error {error} exceeds {TOL}")
    return error


def _sigmoid(value):
    with np.errstate(under="ignore"):
        return np.exp(-np.logaddexp(0.0, -value))


def verify(inputs, results, *, ntrain=8192, ntest=2048):
    """Rebuild controls and forecasts. The live runner checks the three reader channels."""
    if any(type(n) is not int or n <= 0 for n in (ntrain, ntest)):
        raise ValueError("Expected positive integer split sizes")
    n = ntrain + 3 * ntest
    states = _array(inputs, "states", (3, n, 16))
    base = _array(inputs, "base", (3, n, 3))
    labels = _array(inputs, "labels", (ntrain, 2), np.uint8)
    features = _array(results, "features", (3, n, 5, 16))
    rms = _array(results, "rms", (4,))
    coef = _array(results, "coef", (3, 3, 6, 17))
    center = _array(results, "trainCenter", (3, 3, 6, 16))
    scale = _array(results, "trainScale", center.shape)
    probability = _array(results, "probabilities", (3, n, 7, 3))
    if (labels > 1).any() or (rms <= 0).any() or (scale < 1e-12).any():
        raise ValueError("Invalid binary labels or calibration scales")
    if (
        not ((base > 0) & (base < 1)).all()
        or not ((probability >= 0) & (probability <= 1)).all()
    ):
        raise ValueError("Invalid base or calibrated probability")
    rows = (np.arange(ntrain), *(np.flatnonzero(labels[:, 0] == b) for b in (0, 1)))
    if any(len(indices) == 0 for indices in rows):
        raise ValueError("Empty conditional training group")

    z = 0.15 * np.tanh(states.reshape(3, n, 2, 8).swapaxes(-1, -2))
    write = z.reshape(3, n, 16) / rms[3]
    cross = z[..., 0] * z[..., 1]
    product = np.concatenate((cross, cross**2), axis=-1)
    errors = {
        "writeMax": _check(features[:, :, 3], write, "write"),
        "productMax": _check(features[:, :, 4], product, "product"),
    }
    logits = np.log(base) - np.log1p(-base)
    expected = np.empty_like(probability)
    means = np.empty_like(center)
    scales = np.empty_like(scale)
    gradient = np.empty_like(coef)
    for seed in range(3):
        for c, indices in enumerate(rows):
            offset = logits[seed, :, c]
            target = labels[indices, int(c > 0)]
            padded = np.zeros((n, 16))
            padded[:, 0] = offset
            bank = (
                *features[seed, :, :3].transpose(1, 0, 2),
                write[seed],
                product[seed],
                padded,
            )
            for arm, raw in enumerate(bank):
                train = raw[indices]
                mu = means[seed, c, arm] = train.mean(axis=0)
                sd = scales[seed, c, arm] = np.maximum(train.std(axis=0), 1e-12)
                standardized = (raw - mu) / sd
                w = coef[seed, c, arm]
                adjustment = np.einsum("ij,j->i", standardized, w[1:])
                p = _sigmoid(offset + w[0] + adjustment)
                expected[seed, :, arm, c] = p
                if arm == 0:
                    # Silent sets the raw interaction to zero BEFORE centering.
                    expected[seed, :, 6, c] = _sigmoid(
                        offset + w[0] - (mu / sd) @ w[1:]
                    )
                # Diagnostic only. The registered fit stops after twelve steps.
                residual = p[indices] - target
                g = gradient[seed, c, arm]
                g[0] = residual.mean()
                g[1:] = (residual[:, None] * standardized[indices]).mean(
                    axis=0
                ) + 0.001 * w[1:]
    errors.update(
        trainCenterMax=_check(center, means, "training center"),
        trainScaleMax=_check(scale, scales, "training scale"),
        probabilityMax=_check(probability, expected, "probability"),
    )
    normal = slice(ntrain, ntrain + ntest)
    bad = slice(ntrain + ntest, ntrain + 2 * ntest)
    restored = slice(ntrain + 2 * ntest, n)
    recovery = {
        name: _check(a[:, restored], a[:, normal], "restored " + name)
        for name, a in (
            ("states", states),
            ("base", base),
            ("features", features),
            ("probabilities", probability),
        )
    }
    errors["restoredMax"] = max(recovery.values())
    shift = np.abs(probability[:, normal, 0] - probability[:, bad, 0])
    changed = (shift.max(axis=-1) > TOL).sum(axis=1)
    if not changed.all():
        raise ValueError("No damaged hidden forecast changed for at least one seed")
    return {
        **errors,
        "maximum": max(errors.values()),
        "restoredErrors": recovery,
        "changedProbabilities": changed.tolist(),
        "damageMax": shift.max(axis=1).tolist(),
        "trainingRows": [len(row) for row in rows],
        "gradientMax": float(np.abs(gradient).max()),
        "gradientByFit": np.abs(gradient).max(axis=-1).tolist(),
    }
