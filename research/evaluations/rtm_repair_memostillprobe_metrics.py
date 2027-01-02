"""R8366 and R8369. Compare frozen policies at fixed history reversal rates."""

import numpy as np
from rtm_repair_memostill_metrics import _binary, _contrast, _copies


def _evaluate(success, group, valid_weight, seed):
    counts = success.sum(axis=0, dtype=np.int64)
    weighted = valid_weight * success[:, 0].astype(np.int64) + success[:, 1]
    totals = _copies(group, seed) @ weighted
    rivals = np.column_stack((totals[:, 1:5].max(axis=1), totals[:, 5:].max(axis=1)))
    denominator = 256 * (valid_weight + 1)
    stats, passed = _contrast(totals, rivals, denominator)
    # Retain the same decisions across the full sensitivity grid.
    stale = np.array([0, 10, 25, 50, 100])
    mixture = np.column_stack((100 - stale, stale))
    return {
        "counts": counts,
        "expected": totals[0] / denominator,
        "sensitivity": mixture @ counts / 25600,
        **stats,
        "improved": passed[0],
        "internal": passed.all(),
    }


def metrics(success, group):
    """Assess the choice of second question at 25% reversal probability."""
    return _evaluate(_binary(success, (256, 2, 11)), group, 3, 836204)


def calibrated(success, group):
    """Assess training-only calibration at 10% reversal probability."""
    result = _evaluate(_binary(success, (256, 2, 9)), group, 9, 836804)
    valid = result["counts"][0]
    loss = (valid[2] - valid[0]) / 256
    result["loss"] = loss
    result["improved"] &= loss <= 0.02
    result["internal"] &= loss <= 0.02
    return result
