"""Weighted terminal decisions and intervention prices for one distribution."""

import numpy as np

ARMS = (
    "adaptive",
    "direct",
    "fixed",
    "greedy",
    "immediate",
    "uniform",
    "none",
    "old",
    "hold",
)


def _check(x, shape, name, *, binary=False, predictions=False):
    if (
        type(x) is not np.ndarray
        or x.shape != shape
        or not np.issubdtype(x.dtype, np.integer)
    ):
        raise ValueError(f"Invalid integer array for {name}")
    if (binary or predictions) and (
        x.dtype != np.int8 or (x < (-1 if predictions else 0)).any() or (x > 1).any()
    ):
        raise ValueError(f"Invalid relation bits for {name}")


def _validate(pred, old, truth, prices, calls, weights):
    if type(weights) is not np.ndarray or weights.ndim != 1 or weights.size == 0:
        raise ValueError("Expected a nonempty vector of weights")
    n = len(weights)
    _check(weights, (n,), "weights")
    _check(old, (n, 4), "old", binary=True)
    _check(truth, (n, 4), "truth", binary=True)
    _check(pred, (len(ARMS), n, 4), "predictions", predictions=True)
    _check(prices, (len(ARMS), n), "prices")
    _check(calls, (len(ARMS), n), "calls")
    if (weights <= 0).any():
        raise ValueError("Expected strictly positive weights")
    if (
        (calls < 0).any()
        or (prices < 0).any()
        or (prices > 3).any()
        or (calls > 3).any()
        or (prices < calls).any()
    ):
        raise ValueError("Invalid diagnostic counts or price")
    for key, values in (("predictions", pred), ("prices", prices), ("calls", calls)):
        if not np.array_equal(values[0], values[1]):
            raise ValueError(f"Adaptive and direct {key} differ")


def summarize(pred, old, truth, prices, calls, weights):
    """Score predictions without refitting or counting reweightings as new rows.

    Counts and averages are respectively weighted totals and per-environment
    means. Decision rates have four times the environment mass as denominator.
    Histogram bins represent final prices 0 through 3. Probe cost enters the
    loss once per environment, independent of how many relations are held.
    """
    _validate(pred, old, truth, prices, calls, weights)
    # Python integers preserve ordering even beyond the int64 or FP64 range
    # of exact consecutive integers.
    mass = weights.astype(object)
    total = sum(mass)

    def weighted(rows):
        return int(mass @ rows.astype(object))

    arms = {}
    for j, name in enumerate(ARMS):
        p = pred[j]
        held = p == -1
        correct = p == truth
        wrong = ~(held | correct)
        trust = p == old
        reverse = ~(held | trust)
        groups = {
            "correct": correct,
            "error": wrong,
            "hold": held,
            "trustGood": trust & correct,
            "trustBad": trust & wrong,
            "reverseGood": reverse & correct,
            "reverseBad": reverse & wrong,
        }
        counts = {k: weighted(mask.sum(axis=1)) for k, mask in groups.items()}
        counts["units"] = weighted(prices[j])
        counts["calls"] = weighted(calls[j])
        counts["loss"] = 16 * counts["error"] + 4 * counts["hold"] + counts["units"]
        arms[name] = {
            "weighted": counts,
            "average": {key: value / total for key, value in counts.items()},
            "rates": {key: counts[key] / (4 * total) for key in groups},
            "stopPriceHistogram": [weighted(prices[j] == i) for i in range(4)],
        }
    candidate = arms["adaptive"]["weighted"]["loss"]
    gaps = {name: arms[name]["weighted"]["loss"] - candidate for name in ARMS[2:]}
    return {
        "environments": len(weights),
        "weight": int(total),
        "directMatches": True,
        "arms": arms,
        "weightedLossGaps": gaps,
        "passed": all(value > 0 for value in gaps.values()),
    }
