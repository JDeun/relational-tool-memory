"""Post-seal finite probability calculation for the two-relay intervention."""

from itertools import product

import numpy as np

ARMS = (
    "base",
    "alwaysRepeat",
    "gatedRaw",
    "gatedOnce",
    "gatedRepeat",
    "directRule",
    "directClosed",
)
LINKS = ("persistent", "independent", "reversed")
DELAYS = (0, 1, 4)
TOL = 1e-9


def _validate(arrays):
    rows, scores, restored = (arrays[k] for k in ("rows", "scores", "restored"))
    if (
        rows.shape != (3456, 8)
        or rows.dtype != np.int64
        or scores.shape != (7, 3456, 2)
        or scores.dtype != np.float64
        or restored.shape != (3456, 2)
        or restored.dtype != np.float64
        or not np.isfinite(scores).all()
        or not np.isfinite(restored).all()
    ):
        raise ValueError("Invalid relay capture")
    signs = (-1, 1)
    cases = product(signs, signs, (0, 1), signs, range(3), range(3), DELAYS, range(8))
    if not np.array_equal(rows, np.array(list(cases), dtype=np.int64)):
        raise ValueError("Missing, reordered or duplicated relay rows")
    if not np.array_equal(restored, scores[0]):
        raise ValueError("Rollback did not restore both original reads")
    old, neighbor, high, obs = rows[:, :4].T
    mismatch = obs != old
    write = mismatch & (high == 1)
    direct = np.column_stack((np.where(write, obs, old), neighbor))
    if not np.array_equal(scores[5], direct):
        raise ValueError("Incorrect direct observation rule")
    # A skip keeps the unedited read. No interference leaves no extra
    # opportunity for a repeated projection after the initial one.
    for i in (1, 2, 3, 4):
        skip = ~(mismatch if i == 1 else write)
        np.testing.assert_allclose(scores[i, skip], scores[0, skip], atol=TOL, rtol=0)
    zero = rows[:, 6] == 0
    np.testing.assert_allclose(scores[3, zero], scores[4, zero], atol=TOL, rtol=0)
    np.testing.assert_allclose(scores[1, write], scores[4, write], atol=TOL, rtol=0)
    return rows, scores, mismatch, write


def _masses(rows):
    """Exact mass for each observable row and the two hidden A outcomes."""
    old, _, high, obs = rows[:, :4].T
    # Error rates in 32nds. An independent rate is averaged over one pulse.
    historical = np.where(high == 1, 2, 12)
    error = np.stack((historical, np.full(len(rows), 7), 14 - historical))
    if_old = np.where(obs == old, 32 - error, error)
    if_changed = 32 - if_old
    weights = np.stack((3 * if_old, if_changed), axis=-1)
    # Integrating out just the response must recover the prior 3:1 ratio
    # separately for every pair, reliability, direction, size, delay and angle.
    sums = weights.reshape(3, 2, 2, 2, 2, 3, 3, 3, 8, 2).sum(4)
    if not (sums == (96, 32)).all():
        raise ArithmeticError("Observation probabilities do not normalize")
    return weights


def _counts(rows, scores, weights):
    # A zero margin is negative. If A changed, its correct sign reverses.
    before = (scores[:, :, 0] > 0) == (rows[:, 0] > 0)
    b = (scores[:, :, 1] > 0) == (rows[:, 1] > 0)
    a = np.stack((before, ~before), axis=-1)
    correct = np.stack((a, np.broadcast_to(b[..., None], a.shape), a & b[..., None]))
    # Keep all gate decisions in integer arithmetic.
    return np.einsum("lns,mans->lam", weights, correct, dtype=np.int64)


def _effects(scores, weights, mismatch, write):
    marginal = weights.sum(-1)
    maxima, means = [], []
    for mass in marginal:
        neighbor, target = [], []
        for arm in range(len(ARMS)):
            if arm in (0, 5):
                neighbor.append(None)
                target.append(None)
                continue
            use = mismatch if arm == 1 else write
            diff = abs(scores[arm, use] - scores[0, use])
            neighbor.append(float(diff[:, 1].max()))
            target.append(float(np.average(diff[:, 0], weights=mass[use])))
        maxima.append(neighbor)
        means.append(target)
    return maxima, means


def grade(arrays):
    """Grade the sealed states under each reliability link, without sampling."""
    rows, scores, mismatch, write = _validate(arrays)
    weights = _masses(rows)
    denominator = 2 * 2 * 2 * 3 * 3 * 3 * 8 * 4 * 32
    np.testing.assert_array_equal(weights.sum((1, 2)), denominator)
    counts = _counts(rows, scores, weights)
    # A second calculation uses the direct rule's conditional risks. High
    # confidence follows the observation, low confidence keeps the old sign.
    reference = denominator * (32 - np.array([2, 7, 12]) + 24) // 64
    np.testing.assert_array_equal(counts[:, 5, 0], reference)
    np.testing.assert_array_equal(counts[:, 5, 1], denominator)
    np.testing.assert_array_equal(counts[:, 5, 2], reference)
    blocks = []
    for delay in DELAYS:
        use = rows[:, 6] == delay
        np.testing.assert_array_equal(weights[:, use].sum((1, 2)), denominator // 3)
        blocks.append(_counts(rows[use], scores[:, use], weights[:, use]))
    np.testing.assert_array_equal(sum(blocks), counts)
    maximum, mean = _effects(scores, weights, mismatch, write)
    closed = float(abs(scores[4] - scores[6]).max())
    flips = int(np.count_nonzero((scores[4] > 0) != (scores[6] > 0)))
    gates = {
        "bothImproved": bool(counts[0, 4, 2] > counts[0, 3, 2]),
        "targetHeld": bool(counts[0, 4, 0] >= counts[0, 3, 0]),
        "neighborHeld": bool(abs(scores[4, :, 1] - scores[0, :, 1]).max() <= TOL),
        "closedWithinTolerance": closed <= TOL,
        "samePredictions": flips == 0,
    }
    direct = {}
    for i in (5, 6):
        delta = counts[:, 4] - counts[:, i]
        direct[ARMS[i]] = {
            "delta": (delta / denominator).tolist(),
            "beatsBoth": (delta[:, 2] > 0).tolist(),
        }
    return {
        "links": list(LINKS),
        "arms": list(ARMS),
        "metrics": ["A", "B", "both"],
        "denominator": denominator,
        "counts": counts.tolist(),
        "accuracy": (counts / denominator).tolist(),
        "delays": list(DELAYS),
        "byDelay": (np.stack(blocks) / (denominator // 3)).tolist(),
        "maxNeighborEffect": maximum,
        "meanTargetEffect": mean,
        "closedError": closed,
        "closedFlips": flips,
        "restored": True,
        "direct": direct,
        "gates": gates,
        "primary": all(gates.values()),
    }
