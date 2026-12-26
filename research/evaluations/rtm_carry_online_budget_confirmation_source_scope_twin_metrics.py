"""R5749. Matched scope exceptions and paired policy-level inference."""

import numpy as np

ARMS = (
    "c",
    "t",
    "both",
    "cOff",
    "tOff",
    "bothOff",
    "cDirect",
    "tDirect",
    "bothDirect",
    "old",
    "abstain",
)
CONTROLS = tuple(name for name in ARMS if name != "t")
BLIND = ("c", "cOff", "cDirect", "old", "abstain")
FIELDS = ("brier", "accuracy", "loss", "probes")
CALLS = (1, 1, 2, 1, 1, 2, 1, 1, 2, 0, 0)
N = 4096
FEE = 0.02
MARGIN = 0.001
DRAWS = 5000
SEED = 574900


def _codes(a, shape, limit):
    a = np.asarray(a)
    if (
        a.shape != shape
        or a.dtype.kind not in "iu"
        or not ((0 <= a) & (a < limit)).all()
    ):
        raise ValueError("Missing or invalid integer codes")
    return a.astype(np.int64, copy=False)


def _pairs(bits, layout, causes, exceptions, p, target, answers):
    code = np.ravel_multi_index(
        (bits, layout[:, 0], layout[:, 1], causes, exceptions), (64, 4, 2, 4, 2)
    )
    order = np.argsort(code)
    if not np.array_equal(code[order], np.arange(N)):
        raise ValueError(
            "Expected each policy, layout, cause and exception exactly once"
        )
    pairs = order.reshape(-1, 2)
    left, right = pairs.T
    # The paired order is fixed by the full design, never by labels or scores.
    if not np.array_equal(layout[left], layout[right]) or not np.array_equal(
        answers[left, :11], answers[right, :11]
    ):
        raise ValueError("History, alert and C must be identical within twins")
    if not np.array_equal(
        answers[left, 11], 1 - answers[right, 11]
    ) or not np.array_equal(target[left], 1 - target[right]):
        raise ValueError("T query and both outcomes must reverse within twins")
    if not (p[:, ARMS.index("abstain")] == 0.5).all():
        raise ValueError("Abstention must predict one half")
    for arm in BLIND:
        j = ARMS.index(arm)
        if not np.array_equal(p[left, j], p[right, j]):
            raise ValueError(f"Prediction without T changed within a twin: {arm}")
    return pairs


def _resample(per_target, pairs):
    # Sorting by factorial code put all 64 rows of each policy together.
    # Each sampled policy carries both twins, both outputs and every arm.
    costs = per_target[..., FIELDS.index("loss")]
    delta = (
        costs[:, [ARMS.index(c) for c in CONTROLS]] - costs[:, ARMS.index("t"), None]
    )
    grouped = delta[pairs.ravel()].reshape(64, 64, len(CONTROLS), 2).mean(axis=1)
    rng = np.random.Generator(np.random.PCG64(SEED))
    sampled = rng.integers(64, size=(DRAWS, 64))
    counts = np.zeros((DRAWS, 64))
    np.add.at(counts, (np.arange(DRAWS)[:, None], sampled), 1)
    draws = (counts @ grouped.reshape(64, -1) / 64).reshape(DRAWS, len(CONTROLS), 2)
    means = draws.mean(axis=-1)
    by_policy = grouped.mean(axis=-1)
    diff = by_policy.mean(axis=0)
    interval = np.quantile(means, (0.025, 0.975), axis=0).T
    return (
        {
            "difference": diff,
            "interval": interval,
            "targetDifference": grouped.mean(axis=0).T,
            "targetInterval": np.quantile(draws, (0.025, 0.975), axis=0).transpose(
                2, 1, 0
            ),
            "wins": (diff >= MARGIN) & (interval[:, 0] > 0),
        },
        by_policy,
        means,
    )


def evaluate(p, target, bits, layout, causes, exceptions, flag, answers):
    """Score the full design. Contrasts are control loss minus T-only loss."""
    p, flag = np.asarray(p), np.asarray(flag)
    if (
        p.shape != (N, len(ARMS), 2)
        or p.dtype != np.float64
        or not ((p >= 0) & (p <= 1)).all()
        or flag.shape != (N,)
        or flag.dtype.kind != "b"
    ):
        raise ValueError("Expected paired FP64 forecasts and boolean detection flags")
    target = _codes(target, (N, 2), 2)
    bits = _codes(bits, (N,), 64)
    layout = _codes(layout, (N, 2), [4, 2])
    causes = _codes(causes, (N,), 4)
    exceptions = _codes(exceptions, (N,), 2)
    answers = _codes(answers, (N, 12), 2)
    pairs = _pairs(bits, layout, causes, exceptions, p, target, answers)
    truth = target[:, None, :]
    brier = (p - truth) ** 2
    correct = np.where(p == 0.5, 0.5, (p > 0.5) == truth)
    blind = [ARMS.index(a) for a in BLIND]
    pair_brier = brier[pairs].mean(axis=1)[:, blind]
    identity = 0.25 + (p[pairs[:, 0]][:, blind] - 0.5) ** 2
    np.testing.assert_allclose(pair_brier, identity, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(correct[pairs].mean(axis=1)[:, blind], 0.5)

    calls = np.broadcast_to(np.asarray(CALLS)[None, :, None], p.shape)
    # Retain the same query cost for each output, then average them once.
    per_target = np.stack((brier, correct, brier + FEE * calls, calls), axis=-1)
    values = per_target.mean(axis=2)
    confusion = np.bincount(2 * exceptions + flag, minlength=4).reshape(2, 2)
    contrasts, by_policy, bootstrap = _resample(per_target, pairs)
    summary = {
        "means": values.mean(axis=0),
        "byTarget": per_target.mean(axis=0).transpose(1, 0, 2),
        "byCause": np.stack([values[causes == i].mean(axis=0) for i in range(4)]),
        "byException": np.stack(
            [values[exceptions == i].mean(axis=0) for i in range(2)]
        ),
        "detectionConfusion": confusion,
        **contrasts,
    }
    wins = summary["wins"]
    doc = {
        "arms": list(ARMS),
        "controls": list(CONTROLS),
        "fields": list(FIELDS),
        "episodes": N,
        "pairs": len(pairs),
        "policyCount": 64,
        "fee": FEE,
        "margin": MARGIN,
        "draws": DRAWS,
        "bootstrapSeed": SEED,
        "lowerBound": 0.25,
        "boundError": float(np.max(np.abs(pair_brier - identity))),
        "cAccuracy": float(correct[:, ARMS.index("c")].mean()),
        "detectionAccuracy": float(confusion.trace() / N),
        "beatsC": bool(wins[CONTROLS.index("c")]),
        "beatsTOff": bool(wins[CONTROLS.index("tOff")]),
        "beatsAbstain": bool(wins[CONTROLS.index("abstain")]),
        "beatsTDirect": bool(wins[CONTROLS.index("tDirect")]),
        **{key: a.tolist() for key, a in summary.items()},
    }
    doc["passed"] = doc["beatsC"] and doc["beatsTOff"] and doc["beatsAbstain"]
    raw = {
        "predictions": p,
        "target": target,
        "bits": bits,
        "layout": layout,
        "causes": causes,
        "exceptions": exceptions,
        "flag": flag,
        "answers": answers,
        "pairs": pairs,
        "values": values,
        "targetValues": per_target,
        "policyDifference": by_policy,
        "bootstrap": bootstrap,
        **summary,
    }
    return doc, raw
