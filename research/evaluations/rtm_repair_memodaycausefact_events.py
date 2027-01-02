"""Enumerate gross gains and losses from updating only the report direction."""

import numpy as np


def events(scores, bank, policy, labels):
    """Count stale DP transitions with the inferred cause held fixed on both sides."""
    old, truth = bank["old"], bank["truth"]
    n = len(old)
    site, reply = (bank[k][:, :, :, 1, 4] for k in ("site", "reply"))
    tick, prior, cause = (policy[k][:, :, :, 1] for k in ("ticks", "prior", "cause"))
    if (
        n == 0
        or old.shape != (n, 32)
        or truth.shape != (n, 2, 32)
        or not np.isin(old, (-1, 1)).all()
        or not np.isin(truth, (-1, 1)).all()
        or scores.shape != (2, 2, 24, 3, 3, 16, 16)
        or not np.isfinite(scores).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
        or site.shape != (n, 2, 2, 8)
        or site.dtype.kind not in "iu"
        or not np.isin(site, np.arange(32)).all()
        or reply.shape != site.shape
        or not np.isin(reply, (-1, 1)).all()
        or any(
            a.shape != (n, 2, 2, 32)
            or a.dtype.kind not in "iu"
            or not np.isin(a, (0, 1, 2)).all()
            for a in (tick, prior, cause)
        )
        or not (prior == old[:, None, None, :] + 1).all()
        or not (cause == cause[..., :1]).all()
    ):
        raise ValueError(
            "Expected aligned DP observations and one cause per transcript"
        )

    # Index each occurrence directly. Unvisited, single, and paired locations
    # occupy bins 0, 1..2 and 3..5, ordered by the number of conflicting replies.
    selected = site[..., None] == np.arange(32)
    reads = selected.sum(-2)
    if reads.max() > 2:
        raise ValueError("A location received more than two observations")
    conflicts = (selected & (reply[..., None] != old[:, None, None, None, :])).sum(-2)
    group = np.array([0, 1, 3])[reads] + conflicts

    counts = np.zeros((2, 2, 2, 3, 6, 2), np.int64)
    visits = np.zeros((2, 6), np.int64)
    changed = np.zeros_like(visits)
    confusion = np.zeros((2, 2, 3), np.int64)
    for regime in range(2):
        for twin in range(2):
            confusion[regime, twin] = np.bincount(
                cause[:, regime, twin, 0].astype(np.intp), minlength=3
            )
        visits[regime] = np.bincount(group[:, regime].ravel(), minlength=6)
        # Equal directions at a fixed cause have identical predictions. For
        # each remaining event compare all 16 decisions, including both sites
        # if a context occurs twice in the same twin.
        h, twin, address = np.nonzero(tick[:, regime] != prior[:, regime])
        at = h, regime, twin, address
        bins = group[at]
        changed[regime] = np.bincount(bins, minlength=6)
        ctx = address % 16
        side = (truth[h, twin, address] < 0).astype(np.intp)
        facts = labels[ctx, :, side]
        for i, model, j in np.ndindex(2, 2, 3):
            grid = scores[i, model, (0, 3, 4)[j]]
            before = (grid[cause[at], prior[at], ctx] > 0) == facts
            after = (grid[cause[at], tick[at], ctx] > 0) == facts
            for k, mask in enumerate((after & ~before, before & ~after)):
                np.add.at(counts[i, model, regime, j, :, k], bins, mask.sum(-1))
    return {
        "switch": counts,
        "visits": visits,
        "changed": changed,
        "confusion": confusion,
    }
