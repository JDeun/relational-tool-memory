"""Paired, stratified inference for R8350–61, one backbone at a time."""

import numpy as np


def _binary(x, shape):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind != "b":
        raise ValueError(f"Expected Boolean array with shape {shape}")
    return x


def _copies(group, seed):
    """Count request copies in the original panel and each paired resample."""
    group = np.asarray(group)
    if (
        group.shape != (256,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(32), 8))
    ):
        raise ValueError("Expected eight requests in each of 32 language groups")
    draws = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    # Axis one indexes familiar and shifted language, not English and Korean.
    freq = np.eye(8, dtype=np.int64)[draws].sum(axis=2).reshape(4096, 16)
    return np.vstack((np.ones(256, dtype=np.int64), freq[:, group % 16]))


def _contrast(totals, rivals, denominator=256):
    leads = (totals[:, :1] - rivals) / denominator
    interval = np.percentile(leads[1:], [2.5, 97.5], axis=0).T
    passes = (leads[0] >= 0.02) & (interval[:, 0] > 0)
    return {"delta": leads[0], "interval": interval}, passes


def main(success, group, preserved):
    """Score the hard write, treating the soft write as descriptive only."""
    success = _binary(success, (256, 10))
    preserved = _binary(preserved, ())[()]
    totals = _copies(group, 835004) @ success
    rivals = np.column_stack((totals[:, 1:6], totals[:, 6:].max(axis=1)))
    stats, passed = _contrast(totals, rivals)
    improved = preserved & passed[:4].all()
    return {
        "counts": totals[0],
        **stats,
        "improved": improved,
        "internal": improved & passed[5],
    }


def trust(success, group):
    """Use a 9:1 mixture of valid and reversed histories for the primary test."""
    success = _binary(success, (256, 2, 7))
    counts = success.sum(axis=0, dtype=np.int64)
    weighted = 9 * success[:, 0].astype(np.int64) + success[:, 1]
    totals = _copies(group, 835604) @ weighted
    rivals = np.column_stack((totals[:, 1:4].max(axis=1), totals[:, 4:].max(axis=1)))
    stats, passed = _contrast(totals, rivals, 2560)
    loss = (counts[0, 1] - counts[0, 0]) / 256
    improved = (loss <= 0.02) & passed[0]
    reversed_rate = np.array([0.0, 0.25, 0.5, 1.0])[:, None]
    return {
        "counts": counts,
        "expected": totals[0] / 2560,
        "loss": loss,
        "sensitivity": ((1 - reversed_rate) * counts[0] + reversed_rate * counts[1])
        / 256,
        **stats,
        "improved": improved,
        "internal": improved & passed[1],
    }


def _ranks(gap):
    gap = np.asarray(gap)
    if (
        gap.shape != (256, 3)
        or gap.dtype != np.float64
        or not np.isfinite(gap).all()
        or (gap < 0).any()
    ):
        raise ValueError("Expected three finite nonnegative float64 gaps per request")
    priority = np.column_stack((gap[:, 0], -gap[:, 0], gap[:, 1:]))
    return np.argsort(priority, axis=0, kind="stable")


def selected(gap):
    """Select 64 requests each by low hybrid, high hybrid, low hidden and low character gap."""
    chosen = np.zeros((256, 4), dtype=bool)
    chosen[_ranks(gap)[:64], np.arange(4)] = True
    return chosen


def budget(gap, one, two, group):
    """Assign 64 follow-ups anew in every draw, including repeated requests."""
    one = _binary(one, (256, 4))
    two = _binary(two, (256, 4))
    ranks = _ranks(gap)
    copies = _copies(group, 835904)
    base = copies @ one
    gain = two.astype(np.int64) - one
    totals = np.empty((len(copies), 8), dtype=np.float64)
    # Each occurrence is equally likely to receive one of the 64 checks.
    totals[:, 1] = base[:, 0] + 0.25 * (copies @ gain[:, 0])
    for rank, (column, reader) in zip(
        ranks.T, ((0, 1), (2, None), (3, 2), (4, 3)), strict=True
    ):
        # Stable rank puts all copies of an earlier row ahead of later ties.
        # Capping the prefix count lets the cutoff split a block of copies.
        prefix = copies[:, rank].cumsum(axis=1)
        np.minimum(prefix, 64, out=prefix)
        allocated = np.diff(prefix, axis=1, prepend=0)
        totals[:, column] = base[:, 0] + allocated @ gain[rank, 0]
        if reader is not None:
            totals[:, 4 + reader] = base[:, reader] + allocated @ gain[rank, reader]
    rivals = np.column_stack((totals[:, 1:5], totals[:, 5:].max(axis=1)))
    stats, passed = _contrast(totals, rivals)
    return {
        "counts": totals[0],
        **stats,
        "improved": passed[:2].all(),
        "combined": passed[:4].all(),
        "internal": passed.all(),
    }
