"""R5775/76. NumPy replay from archived reader features, without fitting or scoring."""

from numbers import Integral

import numpy as np

TOL = 1e-8


def _float(data, key, shape):
    a = np.asarray(data[key])
    if a.dtype != np.float64 or a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite FP64 {key} of shape {shape}")
    return a


def _error(actual, expected, name):
    value = float(np.max(np.abs(actual - expected)))
    if not value <= TOL:
        raise ValueError(f"{name} error {value} exceeds {TOL}")
    return value


def _choices(p, costs):
    risks = p[..., None] * costs[0] + (1 - p[..., None]) * costs[1]
    return risks.argmin(axis=-1)


def verify(inputs, results, *, ntrain=8192, ntest=2048):
    """Check all seed/row/arm outputs. The first three feature banks require live replay."""
    if any(
        not isinstance(n, Integral) or isinstance(n, bool) or n < 1
        for n in (ntrain, ntest)
    ):
        raise ValueError("Expected positive training and test counts")
    n = ntrain + 3 * ntest
    states = _float(inputs, "states", (3, n, 16))
    logits = _float(inputs, "logits", (3, n, 3))
    y = _float(inputs, "y", (ntrain,))
    costs = _float(inputs, "costs", (2, 3))
    features = _float(results, "features", (3, n, 5, 16))
    rms = _float(results, "rms", (4,))
    coef = _float(results, "coef", (3, 6, 17))
    p = _float(results, "probabilities", (3, n, 6))
    choices = np.asarray(results["choices"])
    if choices.shape != p.shape or choices.dtype.kind not in "iu":
        raise ValueError("Expected an integer choice for every probability")
    if not np.isin(y, (0, 1)).all() or (costs < 0).any() or (rms <= 0).any():
        raise ValueError("Invalid training labels, costs or calibration scales")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid probabilities")

    normal = slice(ntrain, ntrain + ntest)
    damaged = slice(ntrain + ntest, ntrain + 2 * ntest)
    restored = slice(ntrain + 2 * ntest, n)
    z = 0.15 * np.tanh(states.reshape(3, n, 2, 8).swapaxes(-1, -2))
    write = z.reshape(3, n, 16) / rms[3]
    cross = z[..., 0] * z[..., 1]
    product = np.concatenate((cross, cross**2), axis=-1)
    errors = {
        "writeMax": _error(features[:, :, 3], write, "write"),
        "productMax": _error(features[:, :, 4], product, "product"),
    }

    # Fit no parameters. Only the training prefix determines each coordinate's scale.
    base = logits[:, :, 0]
    calibrated = np.empty_like(p)
    centers = np.empty((3, 6, 16))
    scales = np.empty_like(centers)
    for arm in range(6):
        if arm < 3:
            x = features[:, :, arm]
        elif arm == 3:
            x = write
        elif arm == 4:
            x = product
        else:
            x = np.zeros((3, n, 16))
            x[..., 0] = base
        train = x[:, :ntrain]
        centers[:, arm] = train.mean(axis=1)
        scales[:, arm] = np.maximum(train.std(axis=1, ddof=0), 1e-12)
        normalized = (x - centers[:, None, arm]) / scales[:, None, arm]
        adjustment = np.einsum("sni,si->sn", normalized, coef[:, arm, 1:])
        calibrated[..., arm] = base + adjustment + coef[:, None, arm, 0]
    if not np.isfinite(calibrated).all():
        raise ValueError("Nonfinite corrected logits")
    for name, expected in (
        ("trainCenter", centers),
        ("trainScale", scales),
        ("calibratedLogits", calibrated),
    ):
        if name in results:
            errors[name + "Max"] = _error(
                _float(results, name, expected.shape), expected, name
            )
    with np.errstate(under="ignore"):
        predicted = np.exp(-np.logaddexp(0.0, -calibrated))
    errors["probabilityMax"] = _error(p, predicted, "probability")
    for prob in (p, predicted):
        if not np.array_equal(choices, _choices(prob, costs)):
            raise ValueError("Policy choice mismatch")

    recovery = {}
    for name, x in (
        ("states", states),
        ("logits", logits),
        ("features", features),
        ("calibrated", calibrated),
        ("probabilities", p),
    ):
        recovery[name] = _error(x[:, restored], x[:, normal], "restored " + name)
    if not np.array_equal(choices[:, restored], choices[:, normal]):
        raise ValueError("Policy choice was not restored")
    errors["restoredMax"] = max(recovery.values())
    shift = np.abs(p[:, damaged] - p[:, normal])
    changed = (shift > TOL).sum(1)
    if not changed[:, 0].all():
        raise ValueError("Damage did not change the hidden prediction for every seed")
    return {
        **errors,
        "maximum": max(errors.values()),
        "restoredErrors": recovery,
        "checkedChoices": int(choices.size),
        "changedProbabilities": changed.tolist(),
        "changedChoices": (choices[:, damaged] != choices[:, normal]).sum(1).tolist(),
        "damageMax": shift.max(1).tolist(),
    }
