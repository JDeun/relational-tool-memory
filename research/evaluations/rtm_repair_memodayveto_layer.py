"""Learn when a third receipt should replace a two-receipt day prediction."""

import numpy as np

_BLOCKS = (slice(0, 14), slice(0, 4), slice(4, 14))


def _array(value, shape, name):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError(f"Invalid {name}")
    return x.astype(np.float64, copy=False)


def _confidence(logits):
    centered = logits - logits.max(axis=1, keepdims=True)
    return 1 / np.exp(centered).sum(axis=1)


def features(two, three, x2, x3, signal):
    """Describe the old winner a and the candidate b in the same day coordinates."""
    n = len(two)
    two = _array(two, (n, 4), "two-probe logits")
    three = _array(three, (n, 4), "three-probe logits")
    x2 = _array(x2, (n, 4, 11), "two-probe slots")
    x3 = _array(x3, (n, 4, 11), "three-probe slots")
    signal = _array(signal, (n,), "transition signal")
    if (signal < 0).any() or (signal > 1).any():
        raise ValueError("Expected a signal in [0, 1]")
    row = np.arange(n)
    a, b = two.argmax(1), three.argmax(1)
    old = two[row, a] - two[row, b]
    new = three[row, b] - three[row, a]
    change = x3[:, 0, 3:] - x2[:, 0, 3:]
    return np.column_stack(
        (
            old / (1 + old),
            new / (1 + new),
            _confidence(two),
            _confidence(three),
            x2[row, a, 0],
            x2[row, b, 0],
            x2[row, a, 1],
            x2[row, b, 1],
            x2[row, a, 2],
            x2[row, b, 2],
            x3[row, a, 2],
            x3[row, b, 2],
            np.sqrt(np.mean(change**2, axis=1)),
            signal,
        )
    )


def _newton(x, y):
    """Minimize summed logistic loss plus half the squared slope norm."""
    design = np.column_stack((np.ones(len(x)), x))
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    w = np.zeros(design.shape[1])
    w[0] = np.log(y.sum() / (len(y) - y.sum()))
    sign = 1 - 2 * y

    def loss(beta):
        return np.logaddexp(0, sign * (design @ beta)).sum() + 0.5 * (
            beta[1:] @ beta[1:]
        )

    for _ in range(80):
        z = design @ w
        p = np.exp(-np.logaddexp(0, -z))
        gradient = design.T @ (p - y) + penalty @ w
        if np.abs(gradient).max() <= 1e-9:
            return w
        hessian = design.T @ ((p * (1 - p))[:, None] * design) + penalty
        direction = np.linalg.solve(hessian, gradient)
        decrease = gradient @ direction
        current = loss(w)
        # Allow a few ulps when the predicted decrease is below loss precision.
        tolerance = 8 * np.spacing(current)
        scale = 1.0
        for _ in range(50):
            proposal = w - scale * direction
            if loss(proposal) <= current - 1e-4 * scale * decrease + tolerance:
                w = proposal
                break
            scale *= 0.5
        else:
            raise RuntimeError("Logistic line search failed")
    raise RuntimeError("Logistic fit failed the gradient tolerance")


def fit(features, y):
    """Fit full, logits-only and memory-only gates on decisive disagreements."""
    x = _array(features, (len(features), 14), "features")
    y = np.asarray(y)
    if (
        y.shape != (len(x),)
        or y.dtype.kind not in "fiub"
        or not np.array_equal(np.unique(y), [0, 1])
    ):
        raise ValueError("Supply both damaged (0) and repaired (1) examples")
    y = y.astype(np.float64, copy=False)
    weights = np.zeros((3, 15))
    for i, block in enumerate(_BLOCKS):
        fitted = _newton(x[:, block], y)
        weights[i, 0] = fitted[0]
        weights[i, 1:][block] = fitted[1:]
    return weights


def predict(features, weights):
    """Return three raw scores. A nonnegative score accepts the third receipt."""
    x = _array(features, (len(features), 14), "features")
    w = _array(weights, (3, 15), "weights")
    return x @ w[:, 1:].T + w[:, 0]
