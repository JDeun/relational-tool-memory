"""R5742. Cost, gate selectivity and restoration on one chronological flow."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_replay as replay

loss = replay.score.loss
ARMS = (
    "hidden",
    "preMLP",
    "coefficients",
    "direct",
    "main",
    "directBoth",
    "mainBoth",
    "jointOff",
    "zero",
    "half",
    "one",
    "lag",
    "wrong",
    "restored",
    "recent",
    "baseline",
)
PRACTICAL = ("zero", "half", "one", "lag")
REQUIRED = (*PRACTICAL, *ARMS[1:8], "recent", "baseline")
GROUPS = ("high", "low")
SELECT_ARMS = ("hidden", "zero", "one")


def _check_gates(v, g):
    for key, value in (("zero", 0), ("half", 0.5), ("one", 1)):
        np.testing.assert_array_equal(g[..., ARMS.index(key)], value)
    np.testing.assert_array_equal(g[..., ARMS.index("jointOff")], g[..., 0])
    # For equal creation times, no row may use another from that time.
    lag = np.full_like(g[..., 0], 0.5)
    for flag in (False, True):
        rows = np.flatnonzero(v["pr"] == flag)
        ordered = rows[np.lexsort((v["ids"][rows], v["start"][rows]))]
        times = v["start"][ordered]
        previous = np.searchsorted(times, times, side="left") - 1
        available = previous >= 0
        lag[ordered[available]] = g[ordered[previous[available]], :, :, 0]
    np.testing.assert_allclose(g[..., ARMS.index("lag")], lag, rtol=0, atol=1e-12)


def _comparisons(p, y, start, eligible):
    values = loss.score(p, y)
    actions = loss.actions(p)
    np.testing.assert_array_equal(actions, values[..., 3].astype(bool))
    restored = ARMS.index("restored")
    np.testing.assert_array_equal(actions[..., restored], actions[..., 0])
    error = max(
        float(np.max(np.abs(p[..., restored, :] - p[..., 0, :]))),
        float(np.max(np.abs(values[..., restored, -1] - values[..., 0, -1]))),
    )
    delta = values[..., 1:, 0] - values[..., :1, 0]
    difference = delta.mean(axis=0)
    interval = loss.bootstrap(delta, start)
    passed = (difference >= replay.score.MARGIN) & (interval[..., 0] > 0) & eligible

    def all_pass(keys):
        return passed[..., [ARMS.index(key) - 1 for key in keys]].all(axis=-1)

    return {
        "values": values,
        "means": values.mean(axis=0),
        "difference": difference,
        "interval": interval,
        "passed": passed,
        "practical": all_pass(PRACTICAL),
        "unique": all_pass(REQUIRED),
    }, error


def _selectivity(values, gate, start):
    """Compare forced zero minus forced one on the same rows per model/seed."""
    shape = (2, 3, 2)
    counts = np.zeros(shape, dtype=np.int64)
    hours = np.zeros_like(counts)
    means = np.zeros(shape)
    gate_means = np.zeros(shape)
    intervals = np.zeros((*shape, 2))
    arm_means = np.zeros((*shape, len(SELECT_ARMS), len(loss.FIELDS)))
    checks = np.zeros(arm_means.shape[:-1], dtype=np.int64)
    for b, s, side in np.ndindex(shape):
        key = b, s, side
        use = (gate[:, b, s] >= 0.5) if side == 0 else (gate[:, b, s] < 0.5)
        counts[key] = use.sum()
        if not counts[key]:
            # Unobserved cells have zero placeholders and are never eligible.
            continue
        times = start[use]
        hours[key] = len(np.unique(times // 3600))
        scores = values[use, b, s][:, [ARMS.index(a) for a in SELECT_ARMS]]
        delta = scores[:, 1, 0] - scores[:, 2, 0]
        means[key] = delta.mean()
        gate_means[key] = gate[use, b, s].mean()
        arm_means[key] = scores.mean(axis=0)
        checks[key] = scores[..., 3].sum(axis=0)
        intervals[key] = loss.bootstrap(delta, times)
    eligible = (counts >= 30) & (hours >= 12)
    signs = np.stack((intervals[..., 0, 0] > 0, intervals[..., 1, 1] < 0), axis=-1)
    passed = eligible & signs
    return {
        "selectCounts": counts,
        "selectHours": hours,
        "selectMeans": means,
        "selectGateMeans": gate_means,
        "selectArmMeans": arm_means,
        "selectChecks": checks,
        "selectInterval": intervals,
        "selectEligible": eligible,
        "selectPassed": passed,
        "selective": passed.all(axis=-1),
    }


def evaluate(v, probs, g, prior):
    """Primary unadjusted comparisons and a separate R5738-adjusted replay.

    Differences are control minus hidden. Selectivity instead uses forced
    zero minus forced one, with groups ordered gate >= 0.5 then gate < 0.5.
    """
    probs, g = np.asarray(probs), np.asarray(g)
    n = len(v["start"])
    if (
        probs.shape != (n, 2, 3, 14, 3)
        or probs.dtype != np.float64
        or g.shape != probs.shape[:-1]
        or g.dtype.kind != "f"
        or not ((0 <= g) & (g <= 1)).all()
        or v["probs"].shape != (n, 2, 3, 16, 3)
    ):
        raise ValueError("Expected aligned gate and original CI predictions")
    indexes = [replay.score.ARMS.index(k) for k in ("recent", "frequency")]
    inputs = np.concatenate((probs, np.take(v["probs"], indexes, axis=3)), axis=3)
    centered = replay.center.predict({**v, "probs": inputs}, prior)
    _check_gates(v, g)
    baseline = centered["baseline"][:, None, None, :]
    adjusted = centered["adjusted"]
    inputs[..., -1, :] = baseline
    adjusted[..., -1, :] = baseline
    hours = len(np.unique(v["start"] // 3600))
    eligible = n >= 100 and hours >= 12
    primary, error = _comparisons(inputs, v["y"], v["start"], eligible)
    secondary, second_error = _comparisons(adjusted, v["y"], v["start"], eligible)
    gate_error = float(np.max(np.abs(g[..., 0] - g[..., ARMS.index("restored")])))
    restored_error = max(error, second_error, gate_error)
    if restored_error > 1e-8:
        raise ArithmeticError("Gate or prediction failed to restore")
    groups = _selectivity(primary["values"], g[..., 0], v["start"])
    raw = {
        "ids": v["ids"],
        "probs": inputs,
        "g": g,
        "history": centered["history"],
        "baseline": centered["baseline"],
        "adjusted": adjusted,
        **primary,
        **{"adjusted" + k[0].upper() + k[1:]: a for k, a in secondary.items()},
        **groups,
    }
    doc = {
        "count": n,
        "hours": hours,
        "eligible": eligible,
        "restoredError": restored_error,
        "passPractical": bool(primary["practical"].all()),
        "passUnique": bool(primary["unique"].all()),
        "passSelective": bool(groups["selective"].all()),
        "adjustedPassPractical": bool(secondary["practical"].all()),
        "adjustedPassUnique": bool(secondary["unique"].all()),
        "selectGroups": list(GROUPS),
        "selectArms": list(SELECT_ARMS),
    }
    for key, a in raw.items():
        if key not in (
            "ids",
            "probs",
            "g",
            "history",
            "baseline",
            "adjusted",
            "values",
            "adjustedValues",
        ):
            doc[key] = a.tolist()
    return doc, raw
