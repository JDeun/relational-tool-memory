"""R8367 and R8370. Check single-backbone probe and calibration statistics."""

import numpy as np
from rtm_repair_memostill_check import _binary, _contrasts, _copies, _verify


def _replay(success, group, z, *, methods, valid_weight, seed):
    hits = _binary(success, (256, 2, methods))
    counts = np.count_nonzero(hits, axis=0)
    # Pool the two possible histories as integer mass units. Both outcomes
    # and the two corresponding languages travel together in each draw.
    units = valid_weight * hits[:, 0].astype(np.int64) + hits[:, 1]
    totals = _copies(group, seed) @ units
    denominator = (valid_weight + 1) * 256
    delta, interval, passed = _contrasts(
        totals, [(1, 4), (5, methods - 1)], denominator
    )
    # Score the same policies at stale rates of 0, 10, 25, 50 and 100%.
    stale = np.array([0, 2, 5, 10, 20])
    mixture = np.column_stack((20 - stale, stale))
    result = {
        "counts": counts,
        "expected": totals[0] / denominator,
        "sensitivity": (mixture @ counts) / (20 * 256),
        "delta": delta,
        "interval": interval,
    }
    improved = passed[0]
    if methods == 9:
        # R8369 also protects valid histories relative to retaining the mask.
        loss = (counts[0, 2] - counts[0, 0]) / 256
        result["loss"] = np.asarray(loss)
        improved = improved & (loss <= 0.02)
    result["improved"] = np.asarray(improved)
    result["internal"] = np.asarray(improved & passed[1])
    return _verify(z, result)


def check(success, group, z):
    """Reconstruct the two-confirmation comparison at 25% history reversal."""
    return _replay(success, group, z, methods=11, valid_weight=3, seed=836204)


def calibrated(success, group, z):
    """Reconstruct the calibrated one-confirmation comparison at 10% reversal."""
    return _replay(success, group, z, methods=9, valid_weight=9, seed=836804)
