"""R8628/29. Paired one-view source ablations and two-view teacher comparison."""

import numpy as np
import rtm_repair_memodayrank_grade as rank

SEED = 862803
METRICS = rank.METRICS
CONTROLS = (3, 4, 15, 21, 16)


def _gates(delta, lower):
    """Return accuracy decisions per model. The teacher is diagnostic only.

    Replacement also requires timing parity and resource savings, which are
    checked separately from the two accuracy bounds.
    """
    passed = (delta >= 0.02) & (lower > 0)
    return {
        "passed": passed,
        "eligible": passed[:, :, :13].all(axis=(1, 2)),
        "improved": passed[:, :, 0].all(axis=1),
        "teaching": passed[:, :, 1].all(axis=1),
        "close": (lower[:, :, 13] > -0.02).all(axis=1),
    }


def grade(pred, pairs, permutation):
    """Preserve all 22 arm rates. Add five contrasts using the same draws."""
    panel = np.asarray(pred)
    result = rank.grade(panel, pairs, permutation, seed=SEED)
    # R8575 exposes five fixed-comparator slots at indices 0,1,3,4,5.
    # Keep the best direct reader reselected on the original panel only.
    second = panel.copy()
    second[:, :, [1, 2, 11, 12, 13]] = panel[:, :, CONTROLS]
    extra = rank.grade(second, pairs, permutation, seed=SEED)
    for key in ("delta", "interval"):
        added = extra[key].take([0, 1, 3, 4, 5], axis=2)
        result[key] = np.concatenate((result[key], added), axis=2)
    result.update(_gates(result["delta"], result["interval"][..., 0]))
    return result


def recount(pred, pairs, permutation):
    """Rejoin the pairs by prompt ID, using different slots for the controls."""
    panel = np.asarray(pred)
    out = rank.recount(panel, pairs, permutation, seed=SEED)
    columns = np.arange(22)
    columns[[12, 13, 18, 19, 20]] = [3, 4, 15, 21, 16]
    check = rank.recount(panel.take(columns, axis=2), pairs, permutation, seed=SEED)
    for key in ("delta", "interval", "passed"):
        out[key] = np.concatenate((out[key], check[key][:, :, 4:]), axis=2)
    passed = out["passed"]
    out["eligible"] = passed[:, :, :-1].reshape(2, -1).all(axis=1)
    out["improved"] = passed[:, 0, 0] & passed[:, 1, 0]
    out["teaching"] = passed[:, 0, 1] & passed[:, 1, 1]
    out["close"] = out["interval"][:, :, -1, 0].min(axis=1) > -0.02
    return out
