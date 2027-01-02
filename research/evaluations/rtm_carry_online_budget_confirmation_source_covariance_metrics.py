"""R5761. Costed covariance forecasts and paired UTC-hour comparisons."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_replay as replay

score = replay.score
LIVE = (
    "hidden",
    "preMLP",
    "coefficients",
    "product",
    "mlp",
    "off",
    "rotated",
    "restored",
)
ARMS = (*LIVE, "raw", "recent")
REQUIRED = tuple(a for a in ARMS if a not in ("hidden", "restored"))
FIELDS = score.loss.FIELDS
DRAWS = 5000
SEED = 573200


def _forecasts(v, logits, raw):
    n = len(v["start"])
    logits, raw, base = map(np.asarray, (logits, raw, v["base"]))
    if (
        logits.shape != (n, 2, 3, len(LIVE), 3)
        or logits.dtype != np.float64
        or not np.isfinite(logits).all()
        or raw.shape != (n, 3)
        or base.shape != (n, 3)
        or not (base > 0).all()
        or not np.allclose(base.sum(axis=-1), 1, rtol=0, atol=1e-12)
        or v["probs"].shape != (n, 2, 3, len(score.ARMS), 3)
    ):
        raise ValueError("Expected aligned covariance forecasts and base rates")
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    shape = (n, 2, 3, 3)
    base = np.broadcast_to(base[:, None, None], shape)
    off = LIVE.index("off")
    np.testing.assert_allclose(p[..., off, :], base, rtol=0, atol=1e-12)
    # Use the original prior to avoid changing a strict decision threshold
    # solely through the round trip from probabilities to logs and back.
    p[..., off, :] = base
    recent = v["probs"][..., score.ARMS.index("recent"), :]
    extra = np.stack((np.broadcast_to(raw[:, None, None], shape), recent), axis=3)
    return np.concatenate((p, extra), axis=3)


def evaluate(v, logits, raw):
    """Score one flow. Contrast axes follow ARMS[1:], including the restoration audit."""
    forecasts = _forecasts(v, logits, raw)
    n = len(forecasts)
    doc = {
        "rows": n,
        "hours": len(np.unique(v["start"] // 3600)),
        "cases": n * 6,
        "empty": n == 0,
    }
    data = {"ids": v["ids"], "base": v["base"], "forecasts": forecasts}
    if not n:
        return {**doc, "count": 0, "changed": 0, "passed": False}, data

    values = score.loss.score(forecasts, v["y"])
    actions = score.loss.actions(forecasts)
    np.testing.assert_array_equal(actions, values[..., 3].astype(bool))
    error = np.abs(forecasts - forecasts[..., :1, :]).max(axis=-1)
    rotated, restored = (ARMS.index(k) for k in ("rotated", "restored"))
    changed = error[..., rotated] > 1e-7
    action_changes = actions != actions[..., :1]
    restored_cells = np.maximum(
        error[..., restored].max(axis=0),
        np.abs(values[..., restored, -1] - values[..., 0, -1]).max(axis=0),
    )
    restored_mismatch = action_changes[..., restored].sum(axis=0)
    restored_ok = (restored_cells <= 1e-8) & (restored_mismatch == 0)

    delta = values[..., 1:, 0] - values[..., :1, 0]
    intervals = score.loss.bootstrap(delta, v["start"], draws=DRAWS, seed=SEED)
    difference = delta.mean(axis=0)
    wins = (difference >= score.MARGIN) & (intervals[..., 0] > 0)
    required = [ARMS.index(k) - 1 for k in REQUIRED]
    comparisons = wins[..., required].all(axis=-1)
    passes = comparisons & restored_ok & changed.any(axis=0)
    means = values.mean(axis=0)
    # This is only a nonnegative-loss bound, not an estimate of Bayes risk.
    no_room = (means[..., 1:, 0][..., required] < score.MARGIN).any(axis=-1)
    summary = {
        "means": means,
        "difference": difference,
        "interval": intervals,
        "wins": wins,
        "comparisonPasses": comparisons,
        "passes": passes,
        "noRoom": no_room,
        "changedCells": changed.sum(axis=0),
        "restoredCells": restored_cells,
        "restoredMismatches": restored_mismatch,
        "maxChange": error.max(axis=0),
        "changedActions": action_changes.sum(axis=0),
    }
    doc.update(
        {k: a.tolist() for k, a in summary.items()},
        count=int(passes.sum()),
        passed=bool(passes.all()),
        changed=int(changed.sum()),
        changedRows=int(changed.any(axis=(1, 2)).sum()),
        restoredError=float(restored_cells.max()),
        restorationPassed=bool(restored_ok.all()),
    )
    data.update(
        summary, values=values, actions=actions, rotatedChange=error[..., rotated]
    )
    return doc, data
