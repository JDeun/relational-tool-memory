"""A primal map for scalar and rank-four tangent ridge regression."""

import numpy as np


def solve(features, residual, gradient=None):
    x = features.astype(np.float64)
    if gradient is None:
        g = np.ones((len(x), 1))
        basis = np.eye(1)
    else:
        grad = gradient.astype(np.float64)
        eig, vec = np.linalg.eigh(grad @ grad.T)
        if eig[-4] <= 0:
            raise ValueError("Singular rank-four writer")
        basis = (vec[:, -4:].T @ grad) / np.sqrt(eig[-4:, None])
        g = grad @ basis.T
    scale = np.mean((g * g).sum(axis=1))
    kernel = (x @ x.T) * (g @ g.T)
    dual = np.linalg.solve(
        kernel + np.eye(len(x)) * (0.1 * scale), residual.astype(np.float64)
    )
    coef = x.T @ (dual[:, None] * g)
    return coef.astype(np.float32), basis.astype(np.float32), kernel @ dual


def fit(raw, y):
    out = {}
    for arm, feature, grad in (
        ("rtm", "x", "pre"),
        ("post", "x", "late"),
        ("directX", "x", None),
        ("directZ", "z", None),
    ):
        steps = []
        for i in range(2):
            gap = (4 * y - 2) - raw["base"][i]
            w, v, p = solve(
                raw[feature][i], gap, None if grad is None else raw[grad][i]
            )
            steps.append((w, v, np.mean((p - gap) ** 2)))
        for tag, values in zip(
            ("W", "V", "MSE"), zip(*steps, strict=True), strict=True
        ):
            out[arm + tag] = np.stack(values)
    return out
