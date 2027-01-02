"""R8495. Evaluate selective use of a third receipt within shared budgets."""

import numpy as np

_POLICIES = ("Learn", "Always", "Two", "Confidence", "Memory", "Stronger")
ARMS = (
    *(path + mode for path in ("internal", "external", "direct") for mode in _POLICIES),
    "off",
    "archive",
    "trainTwo",
    "trainThree",
    "testTwo",
    "testThree",
    "trainVeto",
    "resetLearn",
    "resetAlways",
    "resetTwo",
)
SUBSETS = ("all", "switched", "steady", "exactSwitch")
CONTRASTS = (
    "always",
    "two",
    "confidence",
    "memory",
    "stronger",
    "trainVeto",
    "resetLearn",
    "off",
    "bestLearned",
    "bestDirect",
    "damagePrevented",
    "repairsLost",
)
SEED = 849504


def _gaps(totals, denominator):
    """Reselect the strongest reader per draw and count veto effects per order."""
    hits = totals[..., : len(ARMS)]
    learned = hits[..., 6:18].max(axis=-1)
    direct = np.maximum(learned, hits[..., 19:25].max(axis=-1))
    gap = hits[..., :1] - hits[..., [1, 2, 3, 4, 5, 24, 25, 18]]
    best = hits[..., :1] - np.stack((learned, direct), axis=-1)
    return np.concatenate((gap, best, totals[..., -2:]), axis=-1) / denominator


def grade(choice, target, age):
    """Estimate paired effects for each backbone, averaging its training seeds."""
    choice, target, age = map(np.asarray, (choice, target, age))
    n = 128 * 64
    if (
        choice.shape != (2, 3, n, len(ARMS))
        or target.shape != (n,)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (choice, target)
        )
    ):
        raise ValueError("Expected 28 readers with four day codes per order")
    t = np.arange(n) % 64
    if age.shape != (n,) or age.dtype.kind not in "iu" or (age < 0).any():
        raise ValueError("Invalid stream age")
    masks = (
        np.ones(n, dtype=bool),
        (age < 4) & (age < t),
        age >= 4,
        (age == 0) & (t > 0),
    )
    # Four adjacent streams compete for one query at every step. All 256
    # orders of such a group share a single multiplicity in each draw.
    wins = (choice == target[:, None]).reshape(2, 3, 32, 4 * 64, len(ARMS))
    learned, always, two = (wins[..., i] for i in range(3))
    fixes = always & ~two
    losses = two & ~always
    saved = losses & learned
    dropped = fixes & ~learned
    outcomes = np.concatenate((wins, saved[..., None], dropped[..., None]), axis=-1)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    weights = np.zeros((4096, 32), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    sizes = np.empty(4, dtype=np.int64)
    counts = np.empty((4, 2, 3, len(ARMS)), dtype=np.int64)
    delta = np.empty((4, 2, len(CONTRASTS)))
    interval = np.empty((*delta.shape, 2))
    for i, mask in enumerate(masks):
        selected = mask.reshape(32, 4 * 64)
        sizes[i] = selected.sum()
        if not sizes[i]:
            raise ValueError(f"No orders in {SUBSETS[i]}")
        sampled_n = weights @ selected.sum(axis=1)
        if (sampled_n == 0).any():
            raise ValueError(f"Empty resampled subset for {SUBSETS[i]}")
        per_seed = outcomes.sum(axis=3, where=selected[..., None], dtype=np.int64)
        counts[i] = per_seed[..., : len(ARMS)].sum(axis=2)
        groups = per_seed.sum(axis=1)
        delta[i] = _gaps(groups.sum(axis=1), 3 * sizes[i])
        sampled = _gaps(weights @ groups, 3 * sampled_n[:, None])
        interval[i] = np.moveaxis(np.quantile(sampled, (0.025, 0.975), axis=1), 0, -1)

    lower = interval[0, ..., 0]
    overall = delta[0]
    # Pool the three training seeds for the conditional protection thresholds.
    # The last two rate columns use all orders in each subset as denominator.
    fixes, losses, saved, dropped = (
        event.sum(axis=(2, 3)) for event in (fixes, losses, saved, dropped)
    )
    protect = (
        (losses.sum(axis=1) > 0)
        & (fixes.sum(axis=1) > 0)
        & (4 * saved.sum(axis=1) >= losses.sum(axis=1))
        & (10 * dropped.sum(axis=1) <= fixes.sum(axis=1))
        & (lower[:, 0] > 0)
    )
    useful = (overall[:, 1] >= 0.005) & (lower[:, 1] > 0)
    intrinsic = ((overall[:, [7, 9]] >= 0.02) & (lower[:, [7, 9]] > 0)).all(axis=1)
    return {
        "counts": counts,
        "sizes": sizes,
        "accuracy": counts.sum(axis=2) / (3 * sizes[:, None, None]),
        "delta": delta,
        "interval": interval,
        "fixes": fixes,
        "losses": losses,
        "saved": saved,
        "dropped": dropped,
        "protect": protect,
        "useful": useful,
        "intrinsic": intrinsic,
    }
