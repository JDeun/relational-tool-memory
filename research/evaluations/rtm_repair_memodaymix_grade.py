"""R8509. Evaluate a trust-weighted read and forecast the source of a reply."""

import numpy as np

_POLICIES = ("Mix", "Always", "Two", "Guard", "Echo", "Logit", "Fixed", "Hard")
ARMS = (
    *(path + mode for path in ("internal", "external", "direct") for mode in _POLICIES),
    "off",
    "archive",
    "trainTwo",
    "trainAdaptive",
    "trainFixed",
    "testTwo",
    "testAdaptive",
    "testFixed",
    "trainVeto",
    "resetMix",
    "resetAlways",
    "resetTwo",
)
SUBSETS = ("all", "switched", "steady", "exactSwitch", "stale", "fresh", "changed")
CONTRASTS = (
    "always",
    "two",
    "guard",
    "echo",
    "logit",
    "fixed",
    "hard",
    "trainVeto",
    "resetMix",
    "off",
    "bestLearned",
    "bestDirect",
    "trainAdaptive",
    "testAdaptive",
)
SEED = 850904


def _gaps(hits, denominator):
    """Compare each control after pooling the sampled groups and seeds."""
    learned = hits[..., 8:24].max(axis=-1)
    direct = np.maximum(learned, hits[..., 25:33].max(axis=-1))
    rivals = np.concatenate(
        (
            hits[..., 1:8],
            hits[..., [32, 33, 24]],
            learned[..., None],
            direct[..., None],
            hits[..., [27, 30]],
        ),
        axis=-1,
    )
    return (hits[..., :1] - rivals) / denominator


def _brier(trust, fixed, selected, stale, weights):
    """Score source probabilities on queried orders, including unchanged echoes."""
    values = []
    rows = np.flatnonzero(selected)
    for probability in (trust, fixed):
        x = np.asarray(probability)
        if x.shape != selected.shape or x.dtype != np.float64:
            raise ValueError("Expected one float64 probability per order")
        p = x[rows]
        if not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Invalid probability of a fresh reply")
        values.append(
            np.bincount(rows // 256, weights=(p - (~stale[rows])) ** 2, minlength=32)
        )
    group_loss = np.stack(values, axis=1)
    n = np.bincount(rows // 256, minlength=32)
    brier = group_loss.sum(axis=0) / n.sum()
    gain = np.asarray(brier[1] - brier[0])
    paired = (weights @ (group_loss[:, 1] - group_loss[:, 0])) / (weights @ n)
    interval = np.quantile(paired, (0.025, 0.975))
    return {
        "brier": brier,
        "brierGain": gain,
        "brierInterval": interval,
        "calibrated": np.asarray((gain >= 0.01) & (interval[0] > 0)),
    }


def grade(choice, target, age, selected, stale, changed, trust, fixed):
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
        raise ValueError("Expected 36 readers with four day codes per order")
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
        per_seed = wins.sum(axis=3, where=included[..., None], dtype=np.int64)
        counts[i] = per_seed.sum(axis=2)
        groups = per_seed.sum(axis=1)
        delta[i] = _gaps(groups.sum(axis=1), 3 * sizes[i])
        sampled = _gaps(weights @ groups, 3 * sampled_n[:, None])
        interval[i] = np.moveaxis(np.quantile(sampled, (0.025, 0.975), axis=1), 0, -1)

    lower = interval[0, ..., 0]
    overall = delta[0]

    def passes(cols, threshold):
        return ((overall[:, cols] >= threshold) & (lower[:, cols] > 0)).all(axis=1)

    return {
        "counts": counts,
        "sizes": sizes,
        "accuracy": counts.sum(axis=2) / (3 * sizes[:, None, None]),
        "delta": delta,
        "interval": interval,
        **_brier(trust, fixed, selected, stale, weights),
        "adaptive": passes([2, 5], 0.001),
        "location": passes([4, 10], 0.002),
        "useful": passes([1], 0.005),
        "intrinsic": passes([9, 11], 0.02),
    }
