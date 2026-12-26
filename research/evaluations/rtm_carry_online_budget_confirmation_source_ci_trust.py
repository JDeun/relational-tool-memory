"""R5733. Use completed durations only for short, event-matched histories."""

from numbers import Real

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_loss as loss
import rtm_carry_online_budget_confirmation_source_ci_score as prior

ARMS = prior.ARMS
GRID = np.arange(11) / 10
POLICIES = ("original", "fallback", "fixed", "gated")
GROUPS = ("use", "ignore")
DIRECT = ("direct", *prior.fit.direct.ARMS)


def _inputs(age_cut, data):
    if (
        isinstance(age_cut, bool)
        or not isinstance(age_cut, Real)
        or not np.isfinite(age_cut)
        or age_cut < 0
    ):
        raise ValueError("Expected a finite nonnegative age threshold in seconds")
    raw, x, start, y, p, q = (
        np.asarray(data[k])
        for k in ("observations", "x", "start", "y", "probs", "fallback")
    )
    if y.ndim != 1 or not len(y):
        raise ValueError("Expected a nonempty vector of outcomes")
    n = len(y)
    if (
        raw.shape != (n, 16)
        or x.shape != (n, 2, 8)
        or start.shape != (n,)
        or start.dtype.kind not in "iu"
        or p.shape != (n, 2, 3, len(ARMS), 3)
        or q.shape != (n, 3, 3)
        or not np.isfinite(raw).all()
        or not np.isfinite(x).all()
        or (raw[:, 4] < 0).any()
        or not np.isin(x[:, 1, 4], (-1, 1)).all()
        or not np.isin(x[:, 1, 5], (-1, -0.5, 0, 0.5, 1)).all()
    ):
        raise ValueError("Invalid CI features, durations or forecast axes")
    loss.forecast(p)
    loss.forecast(q)
    # x[:,1,4] is the current PR sign. A tie among the four past events qualifies.
    use = (raw[:, 4] <= age_cut) & (x[:, 1, 4] * x[:, 1, 5] >= 0)
    q = np.broadcast_to(q[:, None, :, None, :], p.shape)
    gated = np.where(use[:, None, None, None, None], p, q)
    return use, p, q, gated, y, start


def _blend(p, q, weight):
    # Preserve endpoints and identical forecasts exactly, including on price ties.
    return np.where(weight == 1, p, q + weight * (p - q))


def choose(age_cut, validation):
    """Select one original-probability weight per arm and a gated direct control."""
    _, p, q, gated, y, _ = _inputs(age_cut, validation)
    risks = np.stack(
        [loss.score(_blend(p, q, w), y)[..., 0].mean(axis=(0, 1, 2)) for w in GRID]
    )
    means = loss.score(gated, y).mean(axis=0)
    return {
        "ageCut": float(age_cut),
        "weights": GRID[risks.argmin(axis=0)].tolist(),
        "selected": prior.select(means),
        "grid": GRID.tolist(),
        "validationLoss": risks.tolist(),
        "gatedLoss": means[..., 0].mean(axis=(0, 1)).tolist(),
    }


def _groups(use, advantage, start):
    counts, hours, differences, intervals = [], [], [], []
    for group in (use, ~use):
        counts.append(int(group.sum()))
        hours.append(len(np.unique(start[group] // 3600)))
        if group.any():
            differences.append(advantage[group].mean(axis=0))
            intervals.append(loss.bootstrap(advantage[group], start[group]))
        else:
            # The empty-group placeholders cannot support a passing decision.
            differences.append(np.zeros(advantage.shape[1:]))
            intervals.append(np.zeros((*advantage.shape[1:], 2)))
    return counts, hours, np.stack(differences), np.stack(intervals)


def summarize(age_cut, validation, test, selected):
    """Evaluate fixed validation choices. The R5732 direct control stays required."""
    return evaluate_choices(choose(age_cut, validation), test, selected)


def evaluate_choices(choices, test, selected, additional=()):
    """Use already frozen mixture weights without reading any selection data."""
    age_cut = choices["ageCut"]
    if any(a not in DIRECT for a in (selected, choices["selected"], *additional)):
        raise ValueError("Expected direct controls")
    weights = np.asarray(choices["weights"])
    if weights.shape != (len(ARMS),) or not np.isin(weights, GRID).all():
        raise ValueError("Unexpected mixture weights")
    use, p, q, gated, y, start = _inputs(age_cut, test)
    fixed = _blend(p, q, weights[:, None])
    values = np.stack([loss.score(a, y) for a in (p, q, fixed, gated)], axis=-2)
    means = values.mean(axis=0)
    risks = values[..., 0]
    counts, hours, contrast, bounds = _groups(use, risks[..., 1] - risks[..., 0], start)
    eligible = min(counts) >= 30 and min(hours) >= 12
    crossover = eligible & (bounds[0, ..., 0] > 0) & (bounds[1, ..., 1] < 0)
    # Three own-policy contrasts, followed by gated control versus gated hidden.
    delta = np.concatenate(
        (risks[..., :3] - risks[..., 3:], risks[..., 3:] - risks[:, :, :, :1, 3:]),
        axis=-1,
    )
    diff = delta.mean(axis=0)
    ci = loss.bootstrap(delta, start)
    passed = eligible & (diff >= prior.MARGIN) & (ci[..., 0] > 0)
    practical = passed[..., :3].all(axis=-1)
    required = list(
        dict.fromkeys(
            (
                "main",
                "jointOff",
                "preMLP",
                "coefficients",
                "direct",
                selected,
                choices["selected"],
                *additional,
            )
        )
    )
    unique = passed[:, :, [ARMS.index(a) for a in required], 3].all(axis=-1)
    raw = {
        "use": use,
        "weights": weights,
        "gated": gated,
        "fixed": fixed,
        "values": values,
        "means": means,
        "groupCounts": np.asarray(counts),
        "groupHours": np.asarray(hours),
        "groupDifference": contrast,
        "groupInterval": bounds,
        "difference": diff,
        "interval": ci,
        "passed": passed,
        "crossover": crossover,
        "practical": practical,
        "unique": unique,
    }
    if any(not np.isfinite(a).all() for a in raw.values()):
        raise ArithmeticError("Nonfinite CI trust result")
    doc = {
        "choices": choices,
        "selected": selected,
        "required": required,
        "arms": list(ARMS),
        "fields": list(loss.FIELDS),
        "groups": list(GROUPS),
        "policies": list(POLICIES),
        "contrasts": [
            "original-gated",
            "fallback-gated",
            "fixed-gated",
            "gated-hiddenGated",
        ],
        "groupCounts": counts,
        "groupHours": hours,
        "eligible": eligible,
        "passCrossover": bool(crossover[..., 0].all()),
        "passPractical": bool(practical[..., 0].all()),
        "passUnique": bool(unique.all()),
        "crossoverByArm": crossover.all(axis=(0, 1)).tolist(),
        "practicalByArm": practical.all(axis=(0, 1)).tolist(),
        "means": means.tolist(),
        "groupDifference": contrast.tolist(),
        "groupInterval": bounds.tolist(),
        "difference": diff.tolist(),
        "interval": ci.tolist(),
        "axes": {
            "choices": "validationLoss grid arm, weights and gatedLoss by arm",
            "use": "row, true keeps the original forecast",
            "gated/fixed": "row model seed arm class",
            "values": "row model seed arm policy field",
            "means": "model seed arm policy field",
            "groupDifference/Interval": "group model seed arm [bounds], fallback minus original, zero placeholder if empty",
            "difference/interval/passed": "model seed arm contrast [bounds for interval]",
            "crossover/practical": "model seed arm",
            "unique": "model seed",
        },
    }
    return doc, raw
