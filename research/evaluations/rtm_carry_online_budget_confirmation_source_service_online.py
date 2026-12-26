"""R5737. Measure how recently completed forecasts inform trust in durations."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_loss as loss
import rtm_carry_online_budget_confirmation_source_ci_score as prior

ARMS = prior.ARMS
POLICIES = ("zero", "half", "one", "trust", "adaptive")
GROUPS = ("all", "push", "pr")
BINS = ("zero", "interior", "one")
REQUIRED = (
    "main",
    "jointOff",
    "preMLP",
    "coefficients",
    "direct",
    "frequency",
    "knn64",
)
WINDOW = 16


def _history(start, duration, ids):
    if (
        any(
            a.shape != start.shape or a.dtype.kind not in "iu"
            for a in (start, duration, ids)
        )
        or (duration <= 0).any()
        or len(np.unique(ids)) != len(ids)
        or max(int(start.max()), int(duration.max())) > np.iinfo(np.int64).max
    ):
        raise ValueError(
            "Expected unique run IDs, integer start times and positive durations"
        )
    start, duration = start.astype(np.int64), duration.astype(np.int64)
    if (start > np.iinfo(np.int64).max - duration).any():
        raise ValueError("Finish time overflow")
    finish = start + duration
    order = np.lexsort((ids, finish))
    # left excludes all completions at the exact instant of this request.
    end = np.searchsorted(finish[order], start, side="left")
    position = end[:, None] - 1 - np.arange(WINDOW)
    rows = np.where(position >= 0, order[position.clip(min=0)], -1)
    if ((rows >= 0) & (finish[rows] >= start[:, None])).any():
        raise ArithmeticError("Unfinished record in history")
    return finish, rows


def _adaptive(advantage, rows):
    means = np.zeros_like(advantage)
    count = (rows >= 0).sum(axis=1)
    for i in np.flatnonzero(count):
        means[i] = advantage[rows[i, : count[i]]].mean(axis=0)
    weights = (0.5 + means / 0.1).clip(0, 1)
    weights[count < 4] = 0.5
    return means, weights


def _inputs(v, masked):
    p, y, start, duration, ids, pr, use = (
        np.asarray(v[k])
        for k in ("probs", "y", "start", "duration", "ids", "pr", "trust_use")
    )
    masked = np.asarray(masked)
    if (
        start.ndim != 1
        or not len(start)
        or p.shape != (len(start), 2, 3, len(ARMS), 3)
        or masked.shape != p.shape
        or any(a.dtype.kind != "b" or a.shape != start.shape for a in (use, pr))
    ):
        raise ValueError("Invalid service cohort or prediction dimensions")
    finish, rows = _history(start, duration, ids)
    before = loss.score(p, y)[..., 1]
    advantage = loss.score(masked, y)[..., 1] - before
    return p, masked, y, start, finish, pr, use, rows, advantage


def _checks(p, q, start, finish, rows, advantage, adaptive, mixed, values):
    # Alter every outcome unavailable at a middle request, including unfinished
    # older jobs. No decision through that time may respond to the alteration.
    cutoff = np.sort(start)[len(start) // 2]
    changed = advantage.copy()
    changed[finish >= cutoff] = np.where(changed[finish >= cutoff] > 0, -1, 1)
    _, replay = _adaptive(changed, rows)
    np.testing.assert_array_equal(replay[start <= cutoff], adaptive[start <= cutoff])
    np.testing.assert_array_equal(mixed[..., 0, :], q)
    np.testing.assert_array_equal(mixed[..., 1, :], (p + q) / 2)
    np.testing.assert_array_equal(mixed[..., 2, :], p)
    freq = ARMS.index("frequency")
    np.testing.assert_array_equal(p[..., freq, :], q[..., freq, :])
    np.testing.assert_array_equal(adaptive[..., freq], 0.5)
    same = values[..., freq, :, :]
    np.testing.assert_array_equal(same, np.broadcast_to(same[..., :1, :], same.shape))
    errors = {}
    for key, array, control in (
        ("maskedSwap", q, "wrongPeer"),
        ("maskedRestore", q, "restored"),
        ("originalRestore", p, "restored"),
        ("adaptiveRestore", mixed[..., -1, :], "restored"),
    ):
        actual = array[..., ARMS.index(control), :]
        reference = array[..., 0, :]
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-8)
        np.testing.assert_array_equal(loss.actions(actual), loss.actions(reference))
        errors[key] = float(np.max(np.abs(actual - reference)))
    return {
        **errors,
        "futureCutoff": int(cutoff),
        "futureChanged": int((finish >= cutoff).sum()),
        "unchangedWeightsThroughCutoff": int((start <= cutoff).sum()),
        "frequencyIdentical": True,
        "endpointsAndHalfIdentical": True,
    }


def summarize(v, masked):
    """Compare per-arm recent-advantage adaptation to four fixed policies."""
    p, q, y, start, finish, pr, use, rows, advantage = _inputs(v, masked)
    mean, adaptive = _adaptive(advantage, rows)
    weights = np.empty((*adaptive.shape, len(POLICIES)), dtype=np.float64)
    weights[..., :3] = (0, 0.5, 1)
    weights[..., 3] = use[:, None, None, None]
    weights[..., 4] = adaptive
    w = weights[..., None]
    mixed = w * p[..., None, :] + (1 - w) * q[..., None, :]
    values = loss.score(mixed, y)
    checks = _checks(p, q, start, finish, rows, advantage, adaptive, mixed, values)

    groups = (np.ones(len(y), dtype=bool), ~pr, pr)
    counts = [int(g.sum()) for g in groups]
    hours = [len(np.unique(start[g] // 3600)) for g in groups]
    means = np.zeros((len(groups), *values.shape[1:]))
    gate_counts = np.zeros((len(groups), *weights.shape[1:], len(BINS)), dtype=np.int64)
    for i, group in enumerate(groups):
        if counts[i]:
            means[i] = values[group].mean(axis=0)
            selected = weights[group]
            gate_counts[i, ..., 0] = (selected == 0).sum(axis=0)
            gate_counts[i, ..., 2] = (selected == 1).sum(axis=0)
            gate_counts[i, ..., 1] = (
                counts[i] - gate_counts[i, ..., 0] - gate_counts[i, ..., 2]
            )

    # Each paired bootstrap draw uses the same UTC hours for all comparisons.
    risk = values[..., 0]
    delta = risk - risk[..., -1:]
    delta[..., -1] = risk[..., -1] - risk[:, :, :, :1, -1]
    diff = delta.mean(axis=0)
    ci = loss.bootstrap(delta, start)
    eligible = counts[0] >= 100 and hours[0] >= 12
    passed = eligible & (diff >= prior.MARGIN) & (ci[..., 0] > 0)
    practical = passed[..., :4].all(axis=-1)
    unique = passed[:, :, [ARMS.index(k) for k in REQUIRED], -1].all(axis=-1)
    raw = {
        "history": rows,
        "advantage": advantage,
        "recentMean": mean,
        "weights": weights,
        "mixed": mixed,
        "values": values,
        "means": means,
        "gateCounts": gate_counts,
        "difference": diff,
        "interval": ci,
        "passed": passed,
        "practical": practical,
        "unique": unique,
    }
    if any(not np.isfinite(a).all() for a in raw.values()):
        raise ArithmeticError("Nonfinite online score")
    doc = {
        "arms": list(ARMS),
        "required": list(REQUIRED),
        "policies": list(POLICIES),
        "groups": list(GROUPS),
        "fields": list(loss.FIELDS),
        "bins": list(BINS),
        "counts": counts,
        "hours": hours,
        "eligible": eligible,
        "passPractical": bool(practical[..., 0].all()),
        "passUnique": bool(unique.all()),
        "passBoth": bool(practical[..., 0].all() and unique.all()),
        "checks": checks,
        "means": means.tolist(),
        "gateCounts": gate_counts.tolist(),
        "difference": diff.tolist(),
        "interval": ci.tolist(),
        "axes": {
            "history": "row then previous row index, newest completion first, -1 padding",
            "advantage/recentMean": "row model seed arm, masked minus original pre-check Brier",
            "weights/mixed/values": "row model seed arm policy [class for mixed or field for values]",
            "means/gateCounts": "group model seed arm policy field/bin, zeros for absent groups",
            "difference/interval/passed": "model seed arm contrast [bounds for interval]",
            "contrast": "first four policies minus adaptive, then adaptive arm minus adaptive hidden",
            "practical": "model seed arm, all four fixed policy comparisons",
            "unique": "model seed, all required adaptive controls",
        },
    }
    return doc, raw
