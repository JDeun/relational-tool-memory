"""R8516. Compare matched diagnostic routes over intact quartets of streams."""

import numpy as np
from rtm_repair_memodaymix_grade import ARMS

SEED = 851604
ROUTES = ("adaptive", "rotate", "streak")
_READERS = (0, 5, 6, 27, 8, 16)
CONTRASTS = (
    *(ARMS[k] + "Vs" + route for k in _READERS for route in ("Rotate", "Streak")),
    "mixVsGuard",
    "mixVsTwo",
    "mixVsFixed",
    "mixVsLogit",
    "mixVsBestLearned",
    "mixVsOff",
    "mixVsBestDirect",
)
SOURCE_CONTRASTS = (
    "freshGainVsRotate",
    "freshGainVsStreak",
    "changedReductionVsRotate",
    "changedReductionVsStreak",
)


def _contrasts(hits):
    """Compute route differences, then reselect the best adaptive-route rivals."""
    main = hits[:, 0]
    route = [main[..., k] - hits[:, j, :, k] for k in _READERS for j in (1, 2)]
    learned = main[..., 8:24].max(axis=-1)
    direct = np.maximum(learned, main[..., 25:33].max(axis=-1))
    controls = (
        main[..., 3],
        main[..., 2],
        main[..., 6],
        main[..., 5],
        learned,
        main[..., 24],
        direct,
    )
    return np.stack(
        [*route, *(main[..., 0] - control for control in controls)], axis=-1
    )


def grade(choice, target, selected, stale, changed):
    """Score delivery on every order and response source on queried orders."""
    choice, target, selected, stale, changed = map(
        np.asarray, (choice, target, selected, stale, changed)
    )
    n = 128 * 64
    if (
        choice.shape != (3, 2, 3, n, len(ARMS))
        or target.shape != (n,)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (choice, target)
        )
    ):
        raise ValueError("Invalid four-day codes or route layout")
    if (
        selected.shape != (n,)
        or selected.dtype.kind != "b"
        or not (selected.reshape(32, 4, 64).sum(axis=1) == 1).all()
        or any(x.shape != (3, n) or x.dtype.kind != "b" for x in (stale, changed))
        or (stale & ~selected).any()
        or (changed & ~stale).any()
    ):
        raise ValueError("Invalid query budget or source indicators")

    # The first row represents the entire experiment. Every later row is the
    # same resampling of the 32 shared groups for all routes and both outcomes.
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    weights = np.zeros((4097, 32), dtype=np.int64)
    weights[0] = 1
    np.add.at(weights, (np.arange(1, 4097)[:, None], draws), 1)
    wins = (choice == target[:, None]).reshape(3, 2, 3, 32, 256, len(ARMS))
    per_group = wins.sum(axis=4, dtype=np.int64)
    counts = per_group.sum(axis=3)
    groups = per_group.sum(axis=2).transpose(2, 0, 1, 3)
    totals = (weights @ groups.reshape(32, -1)).reshape(4097, 3, 2, len(ARMS))
    gaps = _contrasts(totals) / (3 * n)
    delta = gaps[0]
    interval = np.moveaxis(np.quantile(gaps[1:], (0.025, 0.975), axis=0), 0, -1)

    fresh = selected & ~stale
    source = np.concatenate((fresh, changed), axis=0).reshape(6, 32, 256).sum(axis=2)
    totals = weights @ source.T
    # A quartet always uses 64 extra queries. The denominator does not change
    # across bootstrap draws and the same receipts are shared by all readers.
    effects = (
        np.column_stack(
            (totals[:, :1] - totals[:, 1:3], totals[:, 4:] - totals[:, 3:4])
        )
        / selected.sum()
    )
    source_interval = np.quantile(effects[1:], (0.025, 0.975), axis=0).T

    def passes(cols, threshold):
        return ((delta[:, cols] >= threshold) & (interval[:, cols, 0] > 0)).all(axis=1)

    return {
        "counts": counts,
        "accuracy": counts.sum(axis=2) / (3 * n),
        "delta": delta,
        "interval": interval,
        "freshCounts": totals[0, :3],
        "changedCounts": totals[0, 3:],
        "sourceDelta": effects[0],
        "sourceInterval": source_interval,
        "routing": np.asarray(
            ((effects[0, :2] >= 0.05) & (source_interval[:2, 0] > 0)).all()
        ),
        "useful": passes([0, 1], 0.001),
        "location": passes([15, 16], 0.002),
        "intrinsic": passes([17, 18], 0.02),
    }
