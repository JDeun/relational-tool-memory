"""R8474. Score bounded attenuation and resample complete delivery streams."""

import numpy as np

ARMS = (
    "bounded",
    "full",
    "reset",
    "soft",
    "fixed",
    "lag",
    "unbounded",
    "externalBounded",
    "externalFull",
    "externalReset",
    "externalSoft",
    "externalFixed",
    "externalUnbounded",
    "directBounded",
    "directFull",
    "directReset",
    "directSoft",
    "directFixed",
    "directUnbounded",
    "off",
    "archive",
    "static",
    "trainBayes",
    "testBayes",
)
SUBSETS = ("all", "switched", "steady", "exactSwitch")
CONTRASTS = (
    "full",
    "reset",
    "soft",
    "fixed",
    "lag",
    "unbounded",
    "off",
    "bestLearned",
    "bestDirect",
)
SEED = 847404


def _gaps(hits, denominator):
    """Select the strongest reader after averaging seeds and pooling streams."""
    learned = hits[..., 7:19].max(axis=-1)
    direct = np.maximum(learned, hits[..., 20:24].max(axis=-1))
    rivals = np.concatenate(
        (hits[..., 1:7], hits[..., 19:20], learned[..., None], direct[..., None]),
        axis=-1,
    )
    return (hits[..., :1] - rivals) / denominator


def grade(choice, target, age):
    """Return counts by seed, paired rate contrasts, intervals and model gates."""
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
        raise ValueError("Expected 24 readers with four day codes per order")
    t = np.arange(n) % 64
    if age.shape != (n,) or age.dtype.kind not in "iu" or (age < 0).any():
        raise ValueError("Invalid stream age")
    masks = (
        np.ones(n, dtype=bool),
        (age < 4) & (age < t),
        age >= 4,
        (age == 0) & (t > 0),
    )
    wins = (choice == target[None, None, :, None]).reshape(2, 3, 128, 64, len(ARMS))
    draws = np.random.default_rng(SEED).integers(128, size=(4096, 128))
    weights = np.zeros((4096, 128), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    sizes = np.empty(4, dtype=np.int64)
    counts = np.empty((4, 2, 3, len(ARMS)), dtype=np.int64)
    delta = np.empty((4, 2, len(CONTRASTS)))
    interval = np.empty((*delta.shape, 2))
    for i, mask in enumerate(masks):
        selected = mask.reshape(128, 64)
        sizes[i] = selected.sum()
        if not sizes[i]:
            raise ValueError(f"No orders in {SUBSETS[i]}")
        sampled_n = weights @ selected.sum(axis=1)
        if (sampled_n == 0).any():
            raise ValueError(f"Empty resampled subset for {SUBSETS[i]}")
        per_seed = wins.sum(axis=3, where=selected[..., None], dtype=np.int64)
        counts[i] = per_seed.sum(axis=2)
        # Keep the seed-average numerator integral. Its denominator includes
        # three seeds and the sampled number of eligible orders, not streams.
        streams = per_seed.sum(axis=1)
        delta[i] = _gaps(streams.sum(axis=1), 3 * sizes[i])
        sampled = _gaps(weights @ streams, 3 * sampled_n[:, None])
        interval[i] = np.moveaxis(np.quantile(sampled, (0.025, 0.975), axis=1), 0, -1)
    lower = interval[..., 0]
    adaptation = (
        (delta[1, :, 0] >= 0.005)
        & (lower[1, :, 0] > 0)
        & (lower[0, :, 0] > -0.002)
        & (lower[2, :, 0] > -0.002)
        & (lower[1, :, 2] > 0)
        & (lower[1, :, 4] > 0)
    )
    intrinsic = ((delta[0][:, [6, 8]] >= 0.02) & (lower[0][:, [6, 8]] > 0)).all(axis=1)
    learned_benefit = (lower[0, :, 3] > 0) & (lower[0, :, 5] > 0) & (lower[1, :, 3] > 0)
    return {
        "counts": counts,
        "sizes": sizes,
        "accuracy": counts.sum(axis=2) / (3 * sizes[:, None, None]),
        "delta": delta,
        "interval": interval,
        "adaptation": adaptation,
        "intrinsic": intrinsic,
        "learnedBenefit": learned_benefit,
    }
