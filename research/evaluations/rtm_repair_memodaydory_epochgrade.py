"""Exact conditional risks after sealing every synthetic relay prediction."""

from math import comb

import numpy as np

WORLD = ("persistent", "independent", "reversed")
OUTCOMES = ("A", "B", "both")
PER_RESET = 2 * 2 * 16 * 16**8 * 864


def mass(events):
    """Counts by world, observed event and relative final sign; conditional on reset."""
    high, reset, y1, y2, k = events.T
    pattern = np.array([comb(6, int(i)) for i in k], np.int64)
    after = np.array([-1, 1])
    p = np.array([10, 15])[:, None, None]
    controls = pattern[:, None] * p ** k[:, None] * (16 - p) ** (6 - k[:, None])
    first_plus = np.where(y1[:, None] == 1, p, 16 - p)
    first_same = np.where(y1[:, None] == after, p, 16 - p)
    second = np.where(y2[:, None] == after, p, 16 - p)
    first = np.where(reset[:, None], 16 + 2 * first_plus, 4 * first_same)
    given = np.array([1, 3]) * first * second * controls
    high_mix = np.stack([high * 2, np.ones_like(high), 2 - high * 2])[..., None]
    weights = given[1] * high_mix + given[0] * (2 - high_mix)
    if weights.dtype != np.int64 or (weights < 0).any():
        raise ArithmeticError("Invalid event weights")
    for flag in (0, 1):
        w = weights[:, reset == flag]
        if not np.all(w.sum((1, 2)) * 864 == PER_RESET):
            raise ArithmeticError("World is not normalized")
        # The prior for final A is 3/4 in each generation.
        if not np.all(w.sum(1)[:, 1] * 864 == 3 * PER_RESET // 4):
            raise ArithmeticError("Invalid final state marginal")
    return weights


def tables(rows, scores):
    """Correct A, B and joint hits for each desired relative sign and truth."""
    out = np.zeros((2, 2, 6, 3), np.int64)
    for d in (0, 1):
        mask = (rows[:, 0] == rows[:, 3]) == bool(d)
        if mask.sum() != 864:
            raise ValueError("Missing geometry")
        a, b = rows[mask, :2].T
        read = scores[:, mask, :] > 0
        for t in (0, 1):
            hit_a = read[:, :, 0] == (a * (2 * t - 1) > 0)
            hit_b = read[:, :, 1] == (b > 0)
            out[d, t] = np.stack([hit_a, hit_b, hit_a & hit_b], -1).sum(axis=1)
    return out


def combine(events, decision, weights, table):
    count = np.empty((3, 2, 5, 6, 3), np.int64)
    for reset in range(2):
        sel = events[:, 1] == reset
        joint = np.einsum(
            "wet,ped->wpdt", weights[:, sel], decision[:, sel, None] == [-1, 1]
        )
        count[:, reset] = np.einsum("wpdt,dtam->wpam", joint, table)
    return count


def summarize(counts):
    total = counts.sum(1)
    soft = total[:, 4]
    delta = soft[:, 4, None] - soft[:, [2, 3]]
    boundary = counts[:, :, 4, 4, 2] - counts[:, :, 1, 4, 2]
    if np.any(boundary[:, 0]):
        raise ArithmeticError("Ignoring the boundary should only change reset cases")
    worst = total[:, :, 4, 2].min(axis=0)
    return {
        "jointBeatsBoth": bool((delta[:, :, 2] > 0).all()),
        "AandBHeld": bool((delta[:, :, :2] >= 0).all()),
        "primary": bool((delta[:, :, 2] > 0).all() and (delta[:, :, :2] >= 0).all()),
        "beatsDirectByWorld": (soft[:, 4, 2] > soft[:, 5, 2]).tolist(),
        "resetImprovesAll": bool((boundary[:, 1] > 0).all()),
        "unchangedWithoutReset": bool((boundary[:, 0] == 0).all()),
        "worstBeatsHistory": bool(worst[4] > worst[2]),
        "worstBeatsCurrent": bool(worst[4] > worst[3]),
        "softWorstImprovesBoth": bool(worst[4] > max(worst[2], worst[3])),
    }


def grade(raw):
    from rtm_repair_memodaydory_epoch import META
    from rtm_repair_memodaydory_epochproof import verify

    events = raw["events"]
    weights = mass(events)
    table = tables(raw["rows"], raw["scores"])
    counts = combine(events, raw["decision"], weights, table)
    audit = verify(raw, counts, PER_RESET)
    # With the true reliability link, MAP is an upper bound even if writers
    # exploit the independent geometry. B is known exactly to the direct reader.
    upper = np.stack(
        [weights[:, events[:, 1] == r].max(2).sum(1) * 864 for r in range(2)], 1
    )
    if np.any(counts[:, :, :, :, 0] > upper[:, :, None, None]) or np.any(
        counts[:, :, :, :, 2] > upper[:, :, None, None]
    ):
        raise ArithmeticError("Exceeded observable-information limit")
    np.testing.assert_array_equal(counts[0, :, 2, 5, 2], upper[0])
    np.testing.assert_array_equal(counts[1, :, 3, 5, 2], upper[1])
    if not (counts[:, :, :, 5, 1] == PER_RESET).all():
        raise ArithmeticError("B was not preserved by direct reading")
    stages = []
    for stage in ("decision", "corrupted", "repaired", "rollback"):
        stages.append(combine(events, raw[stage], weights, table)[:, :, 4, 4, 2].sum(1))
    np.testing.assert_array_equal(stages[:2], stages[2:])
    return {
        "worlds": list(WORLD),
        "policies": META["policies"],
        "arms": META["arms"],
        "metrics": list(OUTCOMES),
        "denominatorPerReset": PER_RESET,
        "countsByReset": counts.tolist(),
        "accuracy": (counts.sum(1) / (2 * PER_RESET)).tolist(),
        "upperGivenLink": (upper.sum(1) / (2 * PER_RESET)).tolist(),
        "accuracyByReset": (counts / PER_RESET).tolist(),
        "softJointStages": (np.array(stages) / (2 * PER_RESET)).tolist(),
        "layoutCount": len(raw["rows"]),
        "feasibleLayouts": int(raw["feasible"].sum()),
        "geometryCountsPer864": table.tolist(),
        "independentCounts": audit,
        "gates": summarize(counts),
    }
