"""Label-aware ceilings for a frozen route and four discrete choice policies.

Each decision covers disjoint rows within a single tool. Its best local count
is attainable independently of all other decisions. Summing those counts
therefore maximizes each tool simultaneously, including after any omission.
These are upper bounds, never inference policies.
"""

import numpy as np

CHOICES = ("positive", "reverse", "erase")


def _check(bits):
    if (
        not isinstance(bits, np.ndarray)
        or bits.dtype != np.bool_
        or bits.shape != (8, 8)
    ):
        raise ValueError("Expected 64 Boolean rows in eight physical batches")


def ceilings(layout, truth, arms, selected, controls):
    """Compute pooled and held-tool ceilings relative to the strongest controls."""
    if (
        not isinstance(layout, np.ndarray)
        or layout.dtype != np.int64
        or layout.shape != (8, 4)
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Expected a permutation of the 32 physical pair IDs")
    _check(truth)
    _check(selected)
    if (
        not isinstance(arms, dict)
        or not {*CHOICES, "single", "recent", "read25"} <= arms.keys()
    ):
        raise ValueError("Missing required arms")
    if (
        not isinstance(controls, (tuple, list))
        or not controls
        or not set(controls) <= arms.keys()
    ):
        raise ValueError("Expected named comparison arms")
    for bits in arms.values():
        _check(bits)

    # Restore the tool order without changing the order of rows within a pair.
    order = np.argsort(layout.ravel())

    def ordered(mask):
        return mask.reshape(32, 2)[order].reshape(8, 4, 2)

    hits = {name: ordered(bits == truth) for name, bits in arms.items()}
    baseline = np.stack([hits[k].sum(axis=(1, 2)) for k in controls])
    totals = baseline.sum(axis=1)
    best = int(totals.max())
    best_outside = (totals[:, None] - baseline).max(axis=0)

    def report(by_tool):
        total = int(by_tool.sum())
        omitted = total - by_tool
        gaps = omitted - best_outside
        return {
            "hits": total,
            "scenarioHits": by_tool.tolist(),
            "omissionHits": omitted.tolist(),
            "fullGap": total - best,
            "omissionGaps": gaps.tolist(),
            "passes": bool(total > best and gaps.min() > 0),
        }

    choices = np.stack([hits[k] for k in CHOICES])
    tool = choices.sum(axis=(2, 3)).max(axis=0)
    return {
        "fixed": report((ordered(selected) | hits["read25"]).sum(axis=(1, 2))),
        "row": report(choices.any(axis=0).sum(axis=(1, 2))),
        "pair": report(choices.sum(axis=3).max(axis=0).sum(axis=1)),
        "tool": report(tool),
        "toolSingle": report(np.maximum(tool, hits["single"].sum(axis=(1, 2)))),
    }
