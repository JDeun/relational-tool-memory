"""R5664. Decode three standardized counts from the full frozen state."""

import numpy as np

GRID = np.indices((33, 9, 9)).reshape(3, -1).T
FLOOR = 1e-8
PENALTY = 1e-4


def decoder(features, grid, pairs):
    """Fit each repeat on its 128 historical rows, retaining duplicates.

    Multiplying [features, 1] by beta yields continuous, standardized counts.
    The returned centers, scales and constant flags describe the count targets.
    Confirmation outcomes play no role in the regression.
    """
    features, grid, pairs = map(np.asarray, (features, grid, pairs))
    if (
        features.shape != (len(GRID), 8)
        or features.dtype != np.float64
        or not np.isfinite(features).all()
        or grid.dtype.kind not in "iu"
        or not np.array_equal(grid, GRID)
        or pairs.shape != (64, 128, 2)
        or pairs.dtype.kind not in "iu"
        or not ((pairs >= 0) & (pairs <= [len(GRID) - 1, 256])).all()
    ):
        raise ValueError(
            "Expected FP64 states, ordered count triples and paired histories"
        )
    rows = pairs[..., 0]
    target = grid[rows].astype(np.float64)
    constant = (target == target[:, :1]).all(1)
    center = target.mean(axis=1)
    scale = np.maximum(target.std(axis=1, ddof=0), FLOOR)
    y = (target - center[:, None, :]) / scale[:, None, :]

    x = features[rows]
    # Detect repeated nonbinary fractions before averaging can introduce noise.
    excluded = (x == x[:, :1]).all(1)
    x = np.where(excluded[:, None, :], 0.0, x)
    mean = x.mean(axis=1)
    divisor = np.maximum(x.std(axis=1, ddof=0), FLOOR) * np.sqrt(8)
    design = (x - mean[:, None, :]) / divisor[:, None, :]
    xt = design.transpose(0, 2, 1)
    gram = xt @ design + PENALTY * np.eye(8)
    w = np.linalg.solve(gram, xt @ y) / divisor[:, :, None]
    w[excluded] = 0.0
    beta = np.concatenate((w, -mean[:, None, :] @ w), axis=1)
    if not np.isfinite(beta).all():
        raise ArithmeticError("Nonfinite count decoder")
    return beta, center, scale, constant
