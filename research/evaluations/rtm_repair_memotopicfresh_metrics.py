"""Paired decision gains and the independent eight-audit diagnostic for R8098."""

import numpy as np


def _contrasts(counts):
    """Slot minus off, external and the best direct method in this sample."""
    rivals = np.stack(
        (counts[..., 1], counts[..., 2], counts[..., 6:].max(axis=-1)), axis=-1
    )
    return counts[..., :1] - rivals


def _interval(success):
    # Resample whole service pairs, retaining all methods for each sampled pair.
    draw = np.random.default_rng(809802).integers(32, size=(4096, 32))
    sampled = success[:, draw, :].sum(axis=2, dtype=np.int64)
    differences = _contrasts(sampled) / 32
    return np.quantile(differences, (0.025, 0.975), axis=1).transpose(1, 2, 0)


def evaluate(target, amount, selected, receipt):
    """Grade four responses per pair, with actions fixed before receiving audits."""
    for values, shape in ((target, (32, 4)), (amount, (2, 32, 4, 16, 3))):
        if (
            values.shape != shape
            or values.dtype.kind not in "iu"
            or not np.isin(values, (6, 7)).all()
        ):
            raise ValueError("Expected integer quantities six and seven")
    if (
        not (target[:, :2] == target[:, 2:]).all()
        or (target[:, 0] == target[:, 1]).any()
    ):
        raise ValueError("Expected opposite requests repeated in both record orders")
    if (
        selected.shape != (2, 32, 16)
        or selected.dtype.kind != "b"
        or not (selected.sum(axis=1) == 8).all()
        or receipt.shape != selected.shape
        or receipt.dtype.kind != "i"
        or not (receipt[~selected] == -1).all()
        or not np.isin(receipt[selected], (0, 1)).all()
    ):
        raise ValueError(
            "Expected one binary receipt per selected pair and eight pairs per method"
        )

    wins = (amount == target[None, :, :, None, None]).all(axis=2)
    counts = wins.sum(axis=1, dtype=np.int64)
    success = wins[..., 2]
    constrained = counts[..., 2]
    slot = constrained[:, 0]
    gaps = _contrasts(constrained)
    interval = _interval(success)
    improved = (
        (slot >= 24) & (slot - counts[:, 0, 0] >= 4) & (slot - counts[:, 0, 1] >= 2)
    )
    internal = (
        improved
        & (gaps >= 2).all(axis=1)
        & (slot[:, None] - constrained[:, 3:6] >= 1).all(axis=1)
        & (interval[..., 0] > 0).all(axis=1)
    )

    # A receipt for request zero fixes both orders and its complementary request.
    fixed = np.where(selected, receipt + 6 == target[None, :, 0, None], success)
    corrected = fixed.sum(axis=1)
    # Every original failure has probability 8/32 of a uniform, exact recheck.
    expectation = constrained + (32 - constrained) * (8 / 32)
    audit = (corrected[:, 0] >= expectation[:, 0] + 2) & (
        corrected[:, 0] >= corrected[:, 6:].max(axis=1) + 2
    )
    return {
        "wins": wins,
        "counts": counts,
        "delta": gaps / 32,
        "interval": interval,
        "improved": improved,
        "internal": internal,
        "audit": audit,
        "fixed": fixed,
        "expectation": expectation,
    }
