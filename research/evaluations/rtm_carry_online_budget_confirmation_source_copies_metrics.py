"""R5752. Score source attribution across copies under the R5750 signal law."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_bound as bound
import rtm_carry_online_budget_confirmation_source_scope_score as scope

COPIES = (1, 3, 5)
ARMS = ("group", "rows", "new", "old", "off", "damaged")
REPORT_ARMS = (*ARMS, "direct")
CONTROLS = ("rows", "off")
FIELDS = ("brier", "accuracy", "excess")
N = 4096
SEED = 575200
DRAWS = 5000
MARGIN = 0.001


def _codes(a, shape, upper):
    a = np.asarray(a)
    if (
        a.shape != shape
        or a.dtype.kind not in "iu"
        or not ((a >= 0) & (a < upper)).all()
    ):
        raise ValueError("Missing or invalid integer observations")
    return a.astype(np.int64, copy=False)


def _float(a, shape):
    a = np.asarray(a)
    if (
        a.shape != shape
        or a.dtype != np.float64
        or not np.isfinite(a).all()
        or (a < 0).any()
    ):
        raise ValueError("Expected nonnegative finite FP64 values")
    return a


def _design(layout, answers, target):
    policies = np.array(
        [scope.recover(row, a[:9]) for row, a in zip(layout, answers, strict=True)]
    )
    # Actual receipts include each tool's base bit, so remove it first.
    effects = answers[:, 9:12] ^ answers[:, :3]
    code = np.ravel_multi_index((policies, *layout.T, *effects.T), (64, 4, 2, 2, 2, 2))
    order = np.argsort(code)
    if not np.array_equal(code[order], np.arange(N)):
        raise ValueError("Missing or duplicated policy, layout and effect combination")
    signals = np.column_stack((answers[:, 0] ^ answers[:, 4], effects))
    index = signals @ [8, 4, 2, 1]
    # O is fixed within each layout of a policy. Sum over A,B,C and Z,
    # conditioning on O, whose marginal probability is exactly one half.
    masses = np.array(
        [[2 * bound.joint(bits, z) for z in (0, 1)] for bits in bound.SIGNALS],
        dtype=float,
    )
    weights = masses[index]
    np.testing.assert_allclose(
        weights[order].reshape(64, 8, 8, 2).sum(axis=(2, 3)), 1, rtol=0, atol=1e-14
    )
    posterior = np.array(
        [bound.predict(bits, 3)[-1] for bits in bound.SIGNALS], dtype=float
    )
    np.testing.assert_allclose(
        posterior, masses[:, 1] / masses.sum(axis=1), rtol=0, atol=1e-14
    )
    base = answers[:, 3]
    offsets = np.column_stack((base, base ^ answers[:, 7] ^ answers[:, 0]))
    np.testing.assert_array_equal(
        target, offsets[:, None, :] ^ np.arange(2)[None, :, None]
    )
    q = posterior[index, None]
    direct = np.where(offsets == 0, q, 1 - q)
    return order, policies, signals, weights, direct


def _paired(policy_scores):
    losses = policy_scores[:, COPIES.index(3), :, FIELDS.index("brier")]
    delta = losses[:, [ARMS.index(name) for name in CONTROLS]] - losses[:, :1]
    rng = np.random.Generator(np.random.PCG64(SEED))
    sample = rng.integers(64, size=(DRAWS, 64))
    bootstrap = delta[sample].mean(axis=1)
    interval = np.quantile(bootstrap, (0.025, 0.975), axis=0).T
    return delta, bootstrap, interval


def evaluate(predictions, target, layout, answers, restore_error, corrupted_shift):
    """Integrate both target effects before computing paired policy contrasts."""
    p = _float(predictions, (N, 3, 6, 2))
    if (p > 1).any():
        raise ValueError("Invalid probability")
    restore_error = _float(restore_error, (N,))
    corrupted_shift = _float(corrupted_shift, (N,))
    shift = np.abs(p[:, 1, ARMS.index("damaged")] - p[:, 1, 0]).max(axis=1)
    np.testing.assert_allclose(corrupted_shift, shift, atol=1e-14, rtol=0)
    layout = _codes(layout, (N, 2), [4, 2])
    answers = _codes(answers, (N, 12), 2)
    target = _codes(target, (N, 2, 2), 2)
    order, policies, signals, weights, direct = _design(layout, answers, target)
    direct_arm = np.broadcast_to(direct[:, None, None, :], (N, len(COPIES), 1, 2))
    forecasts = np.concatenate((p, direct_arm), axis=2)
    truth = target[:, :, None, None, :]
    prob = forecasts[:, None]
    correct = np.where(prob == 0.5, 0.5, (prob > 0.5) == truth)
    w = weights[:, :, None, None, None]
    brier = (w * (prob - truth) ** 2).sum(axis=1)
    accuracy = (w * correct).sum(axis=1)
    excess = weights.sum(axis=1)[:, None, None, None] * (forecasts - direct_arm) ** 2
    weighted = np.stack((brier, accuracy, excess), axis=-1)
    # Sum the eight A/B/C possibilities, average the eight (S,axis) layouts.
    per_target = weighted[order].reshape(64, 8, 8, 3, 7, 2, 3).sum(axis=2).mean(axis=1)
    by_target = per_target.mean(axis=0).transpose(2, 0, 1, 3)
    policy_scores = per_target.mean(axis=3)
    means = policy_scores.mean(axis=0)
    floor = 83568 / 1176721
    np.testing.assert_allclose(by_target[:, :, -1, 0], floor, rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        by_target[..., 0] - floor, by_target[..., 2], rtol=0, atol=1e-13
    )
    delta, bootstrap, interval = _paired(policy_scores)
    difference = delta.mean(axis=0)
    wins = (difference >= MARGIN) & (interval[:, 0] > 0)
    change = np.ptp(forecasts, axis=1).max(axis=(0, 2))
    primary = bool(
        change[0] <= 1e-10 and shift.max() > 1e-7 and restore_error.max() <= 1e-10
    )
    summary = {
        "means": means,
        "byTarget": by_target,
        "maxChange": change,
        "difference": difference,
        "interval": interval,
        "wins": wins,
    }
    doc = {
        "arms": list(REPORT_ARMS),
        "copies": list(COPIES),
        "fields": list(FIELDS),
        "controls": list(CONTROLS),
        "checks": [3, 3, 3, 0, 3, 3, 3],
        "episodes": N,
        "policyCount": 64,
        "floor": floor,
        "margin": MARGIN,
        "draws": DRAWS,
        "bootstrapSeed": SEED,
        "maxRestoreError": float(restore_error.max()),
        "maxCorruptedShift": float(shift.max()),
        "changedCount": int((shift > 1e-7).sum()),
        "passPrimary": primary,
        "passSecondary": bool(wins.all()),
        "passed": primary,
        **{key: value.tolist() for key, value in summary.items()},
    }
    raw = {
        "policies": policies,
        "signals": signals,
        "weights": weights,
        "direct": direct,
        "policyScores": policy_scores,
        "policyDifference": delta,
        "bootstrap": bootstrap,
        **summary,
    }
    return doc, raw
