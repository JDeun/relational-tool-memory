"""R5676. Score one backbone's static interventions and total expected costs."""

import numpy as np

LAYOUTS = ("base", "duplicate", "expanded", "corrupt", "restored")
ARMS = (
    "hidden",
    "preMLP",
    "coefficients",
    "direct",
    "individual",
    "additive",
    "removed",
    "swap",
    "sham",
)
COST_ARMS = (*ARMS, "original", "rule")
COST_LAYOUTS = ("base", "expanded")
GATES = ("usesRelation", "close", "unique")
UNIQUE = ("preMLP", "coefficients", "direct", "additive", "original", "rule")


def mechanism(probabilities, target):
    """Check the primary hidden readout. Live block checks are separate.

    All arms get descriptive scores against the relationship they receive.
    Corruption and a relation swap each invert the target, so applying both
    restores its sign. Only the registered hidden interventions gate success.
    """
    p, y = np.asarray(probabilities), np.asarray(target)
    if (
        p.shape != (3, len(LAYOUTS), len(ARMS), 32)
        or p.dtype != np.float64
        or not ((p >= 0) & (p <= 1)).all()
        or y.shape != (32,)
        or y.dtype.kind not in "iu"
        or not ((y == 0) | (y == 1)).all()
    ):
        raise ValueError("Expected FP64 probabilities and 32 binary integer labels")

    corrupt = np.array(LAYOUTS) == "corrupt"
    swapped = np.array(ARMS) == "swap"
    expected = y.astype(bool) ^ corrupt[:, None, None] ^ swapped[:, None]
    correct = (p >= 0.5) == expected
    brier = ((p - expected) ** 2).mean(-1)
    all_correct = correct.all(-1)
    hidden = p[:, :, ARMS.index("hidden")]
    base, duplicate, _, bad, restored = hidden.transpose(1, 0, 2)
    swap = p[:, 0, ARMS.index("swap")]
    sham = p[:, 0, ARMS.index("sham")]
    duplicate_error = np.abs(base - duplicate).max(-1)
    sham_error = np.abs(base - sham).max(-1)
    restore_error = np.abs(base - restored).max(-1)
    shift = np.abs(base - swap).min(-1)
    checks = {}
    for name in COST_LAYOUTS:
        j = LAYOUTS.index(name)
        checks[name] = all_correct[:, j, 0] & (brier[:, j, 0] <= 0.005)
    checks.update(
        swap=shift >= 0.8,
        sham=sham_error <= 1e-8,
        duplicate=duplicate_error <= 1e-8,
        restored=restore_error <= 1e-8,
    )
    passed = np.logical_and.reduce(list(checks.values()))
    return {
        "layouts": list(LAYOUTS),
        "arms": list(ARMS),
        "brier": brier.tolist(),
        "accuracy": correct.mean(-1).tolist(),
        "allCorrect": all_correct.tolist(),
        "duplicateMax": duplicate_error.tolist(),
        "shamMax": sham_error.tolist(),
        "restoreMax": restore_error.tolist(),
        "minimumShift": shift.tolist(),
        "corruptSwapMax": np.abs(bad - swap).max(-1).tolist(),
        "checks": {k: v.tolist() for k, v in checks.items()},
        "seedPassed": passed.tolist(),
        "passed": bool(passed.all()),
    }


def compare(costs):
    """Score every seed and layout separately. Positive advantage favors hidden."""
    costs = np.asarray(costs)
    if (
        costs.shape != (3, len(COST_LAYOUTS), len(COST_ARMS))
        or costs.dtype != np.float64
        or not (np.isfinite(costs) & (costs >= 0)).all()
    ):
        raise ValueError(
            "Expected nonnegative finite FP64 total costs for each comparison"
        )
    hidden = costs[..., 0]
    rule = costs[..., COST_ARMS.index("rule")]
    unique = costs[..., [COST_ARMS.index(k) for k in UNIQUE]]
    flags = np.stack(
        (
            costs[..., COST_ARMS.index("individual")] >= hidden + 0.01,
            hidden <= rule + 0.001,
            (unique >= hidden[..., None] + 0.0001).all(-1),
        ),
        axis=-1,
    )
    return {
        "layouts": list(COST_LAYOUTS),
        "controls": list(COST_ARMS[1:]),
        "advantage": (costs[..., 1:] - hidden[..., None]).tolist(),
        "gates": list(GATES),
        "flags": flags.tolist(),
        **{k: bool(flags[..., i].all()) for i, k in enumerate(GATES)},
    }
