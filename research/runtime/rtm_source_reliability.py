"""A prior-centered reliability estimate from counts or frozen RTM features."""

import numpy as np


def response(a, logodds):
    a = np.asarray(a, float)
    if not ((0.5 < a) & (a < 0.9)).all():
        raise ValueError("Success means must be interior to the registered mixture")
    return np.log((a - 0.5) / (0.9 - a)) if logodds else (a - 0.7) / 0.2


def fit(x, mass, success, logodds, penalty=1e-8):
    x, mass, success = (np.asarray(a, float) for a in (x, mass, success))
    if (
        x.ndim != 2
        or x.shape[:1] != mass.shape
        or mass.shape != success.shape
        or not np.isfinite(x).all()
        or not (mass >= 0).all()
        or not np.isclose(mass.sum(), 1, rtol=0, atol=1e-12)
        or not penalty > 0
    ):
        raise ValueError("Invalid design for source reliability")
    y = response(success, logodds)
    rms = float(np.sqrt(mass @ (x * x).sum(-1))) or 1.0
    design = x / rms
    root = mass**0.5
    u, s, vt = np.linalg.svd(root[:, None] * design, full_matrices=False)
    beta = vt.T @ ((s / (s * s + penalty)) * (u.T @ (root * y)))
    err = float(
        abs(2 * (design.T @ (mass * (design @ beta - y)) + penalty * beta)).max()
    )
    if not err < 1e-8:
        raise ArithmeticError("Unverified penalty solution")
    return {
        "rms": rms,
        "coef": beta.tolist(),
        "logodds": logodds,
        "penalty": penalty,
        "stationarity": err,
    }


def accuracy(x, switch, head):
    score = (np.asarray(x) / head["rms"]) @ head["coef"]
    if not np.isfinite(score).all() or not np.isin(switch, (0, 0.25)).all():
        raise ValueError("Unknown switch probability or nonfinite response")
    # 2 sigmoid(t) - 1 = tanh(t/2). The zero vector encodes the prior.
    val = np.tanh(score * 0.5) if head["logodds"] else np.clip(score, -1, 1)
    return 0.7 + (1 - 2 * np.asarray(switch)) * 0.2 * val


def combine(accuracy, old, first, extra):
    a = np.asarray(accuracy)
    if (
        not ((a >= 0.5 - 1e-15) & (a <= 0.9 + 1e-15)).all()
        or not np.isin([old, first, extra], (0, 1)).all()
    ):
        raise ValueError("Invalid observation")
    left = np.where(old == first, 0.8, 0.2)
    right = np.where(old == extra, a, 1 - a)
    yes = left * right
    post = yes / (yes + (1 - left) * (1 - right))
    # At equal reliability, exact conflict is a tie and retains the first answer.
    return np.where((first != extra) & (abs(a - 0.8) < 1e-15), 0.5, post)
