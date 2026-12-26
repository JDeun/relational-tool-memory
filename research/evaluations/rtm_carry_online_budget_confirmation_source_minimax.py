"""R5646. Least-favorable mixture of fitted single- and double-change laws."""

import numpy as np

STEPS = 56


def prior(joint):
    """Return single-change mixture weight, high posterior and the two Brier risks.

    The input is the R5645 training distribution only. The objective is
    pre-check squared error over all mixtures of its two groups.
    """
    joint = np.asarray(joint, dtype=float)
    if joint.ndim != 3 or joint.shape[1:] != (10, 2) or not (joint >= 0).all():
        raise ValueError("Expected a nonnegative row-by-path-by-class law")
    groups = np.stack((joint[:, :6].sum(1), joint[:, 6:].sum(1)))
    weight = groups.sum((1, 2))
    if (
        not np.allclose(weight, 0.5, atol=1e-12, rtol=0)
        or not (groups.sum(2) > 0).all()
    ):
        raise ValueError("Expected balanced groups with full row support")
    groups /= weight[:, None, None]

    def evaluate(alpha):
        mixture = alpha * groups[0] + (1 - alpha) * groups[1]
        p = mixture[:, 1] / mixture.sum(1)
        loss = (groups[:, :, 0] * p**2 + groups[:, :, 1] * (1 - p) ** 2).sum(1)
        return float(loss[0] - loss[1]), p, loss

    # The minimum of affine risks is concave. Its derivative at the unique
    # mixture posterior is the single-change risk minus the double-change risk.
    middle = evaluate(0.5)[0]
    if middle == 0 or np.allclose(
        groups[0], groups[1], atol=0, rtol=8 * np.finfo(float).eps
    ):
        # Equal laws can differ in rounding when summed over six vs four paths.
        alpha = 0.5
    elif evaluate(0.0)[0] <= 0:
        alpha = 0.0
    elif evaluate(1.0)[0] >= 0:
        alpha = 1.0
    else:
        low, high = 0.0, 1.0
        for _ in range(STEPS):
            alpha = (low + high) / 2
            derivative = evaluate(alpha)[0]
            if derivative > 0:
                low = alpha
            elif derivative < 0:
                high = alpha
            else:
                low = high = alpha
        alpha = (low + high) / 2

    _, p, loss = evaluate(alpha)
    # The fitted mixture supplies a lower bound on any worst-case risk.
    # The returned predictor supplies an attainable upper bound.
    mixture = alpha * groups[0] + (1 - alpha) * groups[1]
    floor = (mixture.sum(1) * p * (1 - p)).sum()
    achieved = alpha * loss[0] + (1 - alpha) * loss[1]
    if not (abs(achieved - floor) < 1e-12 and abs(loss.max() - floor) < 1e-12):
        raise ArithmeticError("Unverified pre-check minimax risk")
    return alpha, p, loss
