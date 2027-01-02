"""Post-seal ceilings for a fixed early route and batch-local cost changes."""

import numpy as np

C = 11
DIRECT = (0, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16)


def _array(x, shape, dtype, name):
    if type(x) is not np.ndarray or x.shape != shape or x.dtype != dtype:
        raise ValueError(f"Invalid {name}")
    return x


def _costs(raw, masks):
    ns, peak, start = (
        _array(raw.get(key), (3, 19, 8), np.int64, key)
        for key in ("ns", "peak", "baseline")
    )
    if (ns <= 0).any() or (start <= 0).any() or (peak < start).any():
        raise ValueError("Invalid elapsed time or RSS")
    # One mask is used across all three repetitions. Give selected workers
    # an unrealistically cheap 1 ns run with zero rise above their own RSS.
    # Python integers avoid overflow when summing eight int64 measurements.
    t = ns.astype(object)
    chosen = masks[:, None, :]
    edited_peak = np.where(chosen, start[:, C], peak[:, C])
    lower = {
        "timeNs": np.where(chosen, 1, t[:, C]).sum(axis=-1),
        "peakBytes": edited_peak.max(axis=-1),
        "extraBytes": (edited_peak - start[:, C]).max(axis=-1),
    }
    # A different comparator may set each threshold in each repetition.
    limits = {
        "timeNs": t[:, DIRECT].sum(axis=-1).min(axis=-1),
        "peakBytes": peak[:, DIRECT].max(axis=-1).min(axis=-1),
        "extraBytes": (peak[:, DIRECT] - start[:, DIRECT]).max(axis=-1).min(axis=-1),
    }
    return lower, limits


def _scores(correct, active, scenario, masks):
    # Competitors stay fixed. All editable candidate mistakes become correct,
    # with no collateral harm. Other answers are held exactly as observed.
    hits = correct.sum(axis=(1, 2))
    by = np.stack([correct[:, scenario == s].sum(axis=1) for s in range(8)], axis=1)
    gains = np.stack(
        [((~correct[C]) & active & (scenario == s)).sum(axis=1) for s in range(8)],
        axis=1,
    )
    ceiling = by[C] + masks.astype(np.int64) @ gains
    total = ceiling.sum(1)
    full_gap = total - np.delete(hits, C).max()
    direct_left = (hits[:, None] - by)[list(DIRECT)]
    # Drop a complete scenario for the accuracy gate, not a physical batch.
    gaps = total[:, None] - ceiling - direct_left.max(axis=0)
    return total, full_gap, gaps


def _family(allowed, masks, scores, lower, limits):
    eligible = ~np.any(masks & ~allowed, axis=1)
    total, gap, left = scores
    accuracy = (gap > 0) & (left > 0).all(axis=1)
    resources = np.logical_and.reduce(
        [(values < limits[key]).all(axis=1) for key, values in lower.items()]
    )
    joint = eligible & accuracy & resources
    minimum = None
    winners = []
    required = None
    if joint.any():
        sizes = masks.sum(axis=1)
        minimum = int(sizes[joint].min())
        winners = np.flatnonzero(joint & (sizes == minimum)).tolist()
        required = np.flatnonzero(masks[joint].all(axis=0)).tolist()
    # Both relaxations improve monotonically as the selected set grows.
    # The full allowed mask therefore supplies a compact failure witness.
    end = int(np.flatnonzero((masks == allowed).all(axis=1))[0])
    return {
        "allowedBatches": np.flatnonzero(allowed).tolist(),
        "masks": int(eligible.sum()),
        "accuracyPassMasks": int((eligible & accuracy).sum()),
        "resourcePassMasks": int((eligible & resources).sum()),
        "jointPassMasks": int(joint.sum()),
        "ruledOut": not bool(joint.any()),
        "minimumBatches": minimum,
        "minimumMasks": winners,
        "requiredBatches": required,
        "allAllowed": {
            "mask": end,
            "maxHits": int(total[end]),
            "gapVsBestOther": int(gap[end]),
            "leaveOneOutVsBestDirect": left[end].tolist(),
            "floors": {key: value[end].tolist() for key, value in lower.items()},
            "failedRepeats": {
                key: np.flatnonzero(value[end] >= limits[key]).tolist()
                for key, value in lower.items()
            },
        },
    }


def _matched(raw, correct, scenario, pending, active):
    result = {}
    for other in (12, 13, 14, 17):
        # In exact arithmetic scalar routes have the same early answers.
        # The all-rows write (17) instead shares every retained continuation.
        changeable = ~pending if other == 17 else active
        disagreements = raw["bits"][C] != raw["bits"][other]
        outside = disagreements & ~changeable
        opportunity = changeable & ~correct[other]
        by = np.array([int((opportunity & (scenario == s)).sum()) for s in range(8)])
        observed = correct[C].astype(np.int64) - correct[other]
        item = {
            "possibleDifferenceRows": int(changeable.sum()),
            "observedDisagreements": int(disagreements.sum()),
            "outsideDisagreements": np.argwhere(outside).tolist(),
            "outsideNetHits": int(observed[~changeable].sum()),
            "insideNetHits": int(observed[changeable].sum()),
            "maxExactGain": int(by.sum()),
            "gainOpportunitiesByScenario": by.tolist(),
            "maxExactGainAfterOmission": (by.sum() - by).tolist(),
        }
        if other == 17:
            # Arm 17 is not a direct comparator. Its omission scores are
            # descriptive only. Common tail improvements cannot change this gap.
            item["fixedEarlyGapWithSharedTail"] = int(observed[~pending].sum())
            item["fixedEarlyStrictWinWithSharedTail"] = bool(
                observed[~pending].sum() > 0
            )
        else:
            item["exitMaskDifferences"] = int(
                (
                    (raw["strong"][C] != raw["strong"][other])
                    | (raw["sent"][C] != raw["sent"][other])
                ).sum()
            )
            item["strictOmissionWinRuledOut"] = bool((by.sum() - by <= 0).any())
        result[str(other)] = item
    return result


def analyze(raw, target, layout):
    """Return oracle accuracy ceilings, measured-run cost floors and exact limits.

    Masks select physical batches, with bit zero denoting batch zero. Selecting
    a batch never unlocks its early answers or its zero-amplitude continuations.
    No mask changes the three timing repeats into new accuracy observations.
    """
    if not isinstance(raw, dict):
        raise TypeError("Expected a capture dictionary")
    target = _array(target, (8, 8), np.bool_, "target")
    layout = _array(layout, (8, 4), np.int64, "layout")
    if not np.array_equal(np.sort(layout.ravel()), np.arange(32)):
        raise ValueError("Layout must permute 32 pairs")
    bits, strong, sent = (
        _array(raw.get(k), (19, 8, 8), np.bool_, k) for k in ("bits", "strong", "sent")
    )
    amplitude = _array(raw.get("amplitude"), (19, 8, 8), np.float32, "amplitude")
    if not np.isfinite(amplitude).all() or (strong & sent).any():
        raise ValueError("Invalid route or amplitude")
    scenario = np.repeat(layout // 4, 2, axis=1)
    pending = ~(strong[C] | sent[C])
    active = pending & (amplitude[C] != 0)
    correct = bits == target
    masks = (np.arange(256)[:, None] & (1 << np.arange(8))) != 0
    lower, limits = _costs(raw, masks)
    scores = _scores(correct, active, scenario, masks)
    sets = {
        "pending": pending.any(axis=1),
        "activePending": active.any(axis=1),
        "unrestricted": np.ones(8, dtype=bool),
    }
    return {
        "candidate": C,
        "direct": list(DIRECT),
        "observedHits": int(correct[C].sum()),
        "pendingRows": int(pending.sum()),
        "activePendingRows": int(active.sum()),
        "correctableErrors": int((active & ~correct[C]).sum()),
        "activePendingAccuracy": float(correct[C][active].mean())
        if active.any()
        else None,
        "strictResourceLimits": {k: v.tolist() for k, v in limits.items()},
        "families": {
            k: _family(v, masks, scores, lower, limits) for k, v in sets.items()
        },
        "matched": _matched(raw, correct, scenario, pending, active),
        "scope": [
            "Each mask selects whole physical batches. Bit zero selects batch zero. All unselected observations and competitors are frozen.",
            "Every selected active pending mistake is corrected for free. Selected workers take 1 ns and peak at starting RSS. No layer-42 peak was measured here.",
            "Passing these relaxed gates does not establish feasibility or future speed. Scenario omissions affect accuracy only.",
            "Exact-arithmetic limits are separate from the observed-mask relaxation. Near-boundary routing or compact rounding may create outside disagreements.",
        ],
    }
