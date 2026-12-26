"""R6148–55. Independent population check of decisions and repair scores."""

import numpy as np
from rtm_repair_bridge_oracle import distribution, optimum


def check(hist, raw, pair, prob, buy, metrics, percent=5):
    """Return maximum metric discrepancy or reject invalid coverage and scores."""
    hist, raw, pair, prob, buy, metrics = map(
        np.asarray, (hist, raw, pair, prob, buy, metrics)
    )
    if (
        hist.shape != (384, 6)
        or raw.shape != (384,)
        or pair.shape != (384,)
        or any(x.dtype.kind not in "iu" for x in (hist, raw, pair))
        or not np.isin(hist, (-1, 1)).all()
        or not np.isin(raw, (-1, 1)).all()
        or not np.isin(pair, (0, 1, 2)).all()
    ):
        raise ValueError("Invalid history, report or held operation")
    if (
        prob.shape != (2, 9, 384)
        or prob.dtype.kind != "f"
        or not ((prob >= 0) & (prob <= 1)).all()
        or buy.shape != prob.shape
        or buy.dtype.kind != "b"
        or metrics.shape != (2, 9, 3, 5)
        or metrics.dtype.kind != "f"
        or not np.isfinite(metrics).all()
    ):
        raise ValueError("Invalid predictions, decisions or aggregate scores")
    expected = np.maximum(prob, 1 - prob) < 0.86
    expected[:, 7] = False
    expected[:, 8] = True
    if not np.array_equal(expected, buy):
        raise ValueError("Inspection decision does not follow the registered rule")

    law = distribution(percent)
    floor = float(optimum(percent)["cost"])
    recomputed = np.empty(metrics.shape, dtype=np.float64)
    for i in range(3):
        for direction in (-1, 1):
            rows = hist[(pair == i) & (raw == direction)]
            if len(rows) != len(law) or set(map(tuple, rows)) != law.keys():
                raise ValueError(
                    "Expected every history once per operation and direction"
                )

        use = pair == i
        # Each direction has mass 1/2 because the true field is balanced.
        mass, reliability = np.array([law[tuple(h)] for h in hist[use]], dtype=float).T
        first = np.where(raw[use] == 1, reliability, 1 - reliability)
        p = prob[..., use].astype(np.float64)
        inspect = buy[..., use]
        accuracy = np.where(p >= 0.5, first, 1 - first)
        brier = np.square(p - first) + first * (1 - first)
        error = np.where(inspect, 0.1, 1 - accuracy)
        values = np.stack((accuracy, brier, inspect, error, error + 0.04 * inspect))
        recomputed[:, :, i, :] = np.moveaxis(values @ (mass / 2), 0, -1)

    if min(metrics[..., 4].min(), recomputed[..., 4].min()) < floor - 1e-12:
        raise ValueError("Cost below the exact Bayes minimum")
    discrepancy = float(np.max(np.abs(recomputed - metrics)))
    if discrepancy > 1e-12:
        raise ValueError(f"Population score discrepancy {discrepancy}")
    return discrepancy
