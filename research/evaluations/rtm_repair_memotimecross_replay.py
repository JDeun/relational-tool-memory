"""R8314. Independently reconstruct role and permission scores in NumPy."""

import numpy as np


def _vectors(array, shape):
    a = np.asarray(array)
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite floating point vectors of shape {shape}")
    return a.astype(np.float64, copy=False)


def _unit(a):
    lengths = np.sqrt(np.sum(a * a, axis=-1, keepdims=True))
    return a / np.maximum(lengths, 1e-12)


def _fit(kernel, labels):
    """Solve the regularized positive-definite dual system by factorization."""
    factor = np.linalg.cholesky(kernel + 0.01 * np.eye(len(kernel)))
    return np.linalg.solve(factor.T, np.linalg.solve(factor, labels))


def replay(x, plan, fitted):
    """Use only training labels for both new fits and retain the old directions."""
    old = np.asarray(fitted["directions"])
    if old.ndim != 2 or old.shape[0] == 0:
        raise ValueError("Expected nonempty previous role directions")
    width = old.shape[0]
    old = _vectors(old, (width, 2))
    labels = np.asarray(plan["labels"])
    if (
        labels.shape != (512, 2)
        or labels.dtype.kind != "i"
        or not np.isin(labels, (-1, 1)).all()
    ):
        raise ValueError("Expected two signed role labels per training request")

    def contrast(name):
        clauses = _unit(_vectors(x[name + "Mean"], (512, 2, width)))
        return clauses[:, 0] - clauses[:, 1]

    train, matched, test = map(contrast, ("train", "matched", "test"))
    gram = train @ train.T
    crossed = train.T @ _fit(gram, labels)
    fixed = matched.T @ _fit(matched @ matched.T, labels)
    roles = np.stack([test @ weights for weights in (crossed, fixed, old)], axis=1)

    # A degree-two homogeneous kernel acts on the signed permission label.
    coefficients = _fit(np.square(gram), labels.prod(axis=1))
    quadratic = np.square(test @ train.T) @ coefficients

    # All gates share the same final-token reference, fitted on train alone.
    ref = _unit(_vectors(x["trainQuery"], (512, width)))
    center = _unit(ref.mean(axis=0))
    test_query = _unit(_vectors(x["testQuery"], (512, width)))
    return {
        "roles": roles,
        "cosine": test_query @ center,
        "threshold": np.asarray(1 - 2 * (1 - ref @ center).max()),
        "quadratic": quadratic,
    }
