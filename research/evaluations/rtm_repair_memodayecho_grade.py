"""R8502. Score guarded reads when a third receipt can echo the archive."""

import numpy as np
from rtm_repair_memodayveto_grade import _gaps

_POLICIES = ("Guard", "Always", "Two", "Learn", "FreshOnly", "Confidence")
ARMS = (
    *(path + mode for path in ("internal", "external", "direct") for mode in _POLICIES),
    "off",
    "archive",
    "trainTwo",
    "trainThree",
    "testTwo",
    "testThree",
    "trainVeto",
    "resetGuard",
    "resetAlways",
    "resetTwo",
)
SUBSETS = ("all", "switched", "steady", "exactSwitch", "stale", "fresh", "changed")
CONTRASTS = (
    "always",
    "two",
    "learn",
    "freshOnly",
    "confidence",
    "trainVeto",
    "resetGuard",
    "off",
    "bestLearned",
    "bestDirect",
    "damagePrevented",
    "repairsLost",
)
SEED = 850204


def grade(choice, target, age, selected, stale, changed):
    """Estimate paired effects for each backbone, averaging its training seeds."""
    choice, target, age, selected, stale, changed = map(
        np.asarray, (choice, target, age, selected, stale, changed)
    )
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
    if any(m.shape != (n,) or m.dtype.kind != "b" for m in (selected, stale, changed)):
        raise ValueError("Expected boolean selection, stale and changed masks")
    if (stale & ~selected).any() or (changed & ~stale).any():
        raise ValueError("Expected changed within stale within selected")
    masks = (
        np.ones(n, dtype=bool),
        (age < 4) & (age < t),
        age >= 4,
        (age == 0) & (t > 0),
        stale,
        selected & ~stale,
        changed,
    )
    # Four adjacent streams compete for one query at every step. All 256
    # orders of such a group share a single multiplicity in each draw.
    wins = (choice == target[:, None]).reshape(2, 3, 32, 4 * 64, len(ARMS))
    guard, always, two = (wins[..., i] for i in range(3))
    fixes = always & ~two
    losses = two & ~always
    saved = losses & guard
    dropped = fixes & ~guard
    outcomes = np.concatenate((wins, saved[..., None], dropped[..., None]), axis=-1)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    weights = np.zeros((4096, 32), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    sizes = np.empty(len(SUBSETS), dtype=np.int64)
    counts = np.empty((len(SUBSETS), 2, 3, len(ARMS)), dtype=np.int64)
    delta = np.empty((len(SUBSETS), 2, len(CONTRASTS)))
    interval = np.empty((*delta.shape, 2))
    for i, mask in enumerate(masks):
        included = mask.reshape(32, 4 * 64)
        sizes[i] = included.sum()
        if not sizes[i]:
            raise ValueError(f"No orders in {SUBSETS[i]}")
        sampled_n = weights @ included.sum(axis=1)
        if (sampled_n == 0).any():
            raise ValueError(f"Empty resampled subset for {SUBSETS[i]}")
        per_seed = outcomes.sum(axis=3, where=included[..., None], dtype=np.int64)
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
    robust = (overall[:, 2] >= 0.002) & (lower[:, 2] > 0) & (lower[:, 0] > 0)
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
        "robust": robust,
        "useful": useful,
        "intrinsic": intrinsic,
    }
