"""Independent risk accounting for crossed inspection and repair policies."""

import numpy as np


def check(buy, choice, weight):
    """Return [provider, reader, state, metric] unconditioned probabilities.

    Metrics are total error, inspection rate, and the error mass from skipped
    inspections. A purchased report overrides the reader, so it contributes
    an error exactly when the last index of weight is one.
    """
    buy, choice, weight = map(np.asarray, (buy, choice, weight))
    if (
        buy.ndim != 3
        or choice.ndim != 3
        or buy.dtype != np.bool_
        or choice.dtype != np.bool_
        or buy.shape[1:] != choice.shape[1:]
        or not all(buy.shape)
        or not len(choice)
    ):
        raise ValueError("Expected boolean [M,N,K] and [R,N,K] policy arrays")
    m, n, k = buy.shape
    if (
        weight.shape != (n, 2, 2)
        or weight.dtype.kind != "f"
        or not np.isfinite(weight).all()
        or (weight < 0).any()
        or (weight > 1).any()
    ):
        raise ValueError("Expected nonnegative joint probabilities [N,2,2]")
    tolerance = max(1e-12, 2 * np.finfo(weight.dtype).eps)
    weight = weight.astype(np.float64, copy=False)
    if abs(weight.sum() - 1.0) > tolerance:
        raise ValueError("The joint probabilities must sum to one")

    fault = weight.sum(axis=2)
    total = fault.sum(axis=1)
    misreported = weight[:, :, 1].sum(axis=1)
    out = np.zeros((m, len(choice), k, 3), dtype=np.float64)
    # Limit each temporary matrix to one row block and one policy pair.
    for start in range(0, n, 512):
        sl = slice(start, start + 512)
        for i, policy in enumerate(buy):
            ask = policy[sl]
            paid_errors = np.where(ask, misreported[sl, None], 0.0).sum(axis=0)
            out[i, :, :, 1] += np.where(ask, total[sl, None], 0.0).sum(axis=0)
            for j, reader in enumerate(choice):
                wrong = np.where(reader[sl], fault[sl, 0, None], fault[sl, 1, None])
                skipped = np.where(ask, 0.0, wrong).sum(axis=0)
                out[i, j, :, 0] += paid_errors + skipped
                out[i, j, :, 2] += skipped
    return out
