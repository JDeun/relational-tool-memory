"""Grade additional paired exits on two fixed fallback paths."""

import numpy as np

PRIMARY = 3
FALLBACKS = (2, 8)


def _array(x, dtype, shape):
    if type(x) is not np.ndarray or x.dtype != dtype or x.shape != shape:
        raise ValueError(f"Expected {dtype} array of shape {shape}")


def grade(raw, yes):
    """Report endpoint hits and complete-pair hits separately in fallback order.

    A marginal hit counts a correct additional exit even if the fallback was
    already correct. A fix counts only a previously wrong answer. Leave-one-out
    margins are differences in endpoint hits after removing four related pairs.
    """
    if (
        not isinstance(raw, dict)
        or type(yes) is not np.ndarray
        or yes.ndim != 2
        or not len(yes)
        or len(yes) % 4
    ):
        raise ValueError("Expected complete groups of four pairs")
    n = len(yes)
    _array(yes, np.bool_, (n, 2))
    _array(raw.get("pred"), np.bool_, (2, 9, n, 2))
    _array(raw.get("stop"), np.bool_, (9, n, 2))
    _array(raw.get("ref"), np.int64, (n, 6))
    _array(raw.get("work"), np.int64, (9, n // 4))
    pred, stop, work = raw["pred"], raw["stop"], raw["work"]
    if (work < 0).any():
        raise ValueError("Negative token-layer cost")
    if (stop[0] & ~stop).any() or not np.all(stop[[4, 6, 8]] == stop[PRIMARY]):
        raise ValueError("Inconsistent shared exits")
    extra = stop & ~stop[0]
    if not np.array_equal(extra[..., 0], extra[..., 1]):
        raise ValueError("Additional exits must be whole pairs")
    scenario = raw["ref"][:, 3]
    ids, counts = np.unique(scenario, return_counts=True)
    if not np.all(counts == 4):
        raise ValueError("Expected four pairs per situation")
    # Group by the situation ID, independently of the batch order in work.
    groups = np.argsort(scenario).reshape(-1, 4)
    right = pred == yes
    hits = right.sum((2, 3))
    both = right.all(-1).sum(-1)
    remaining = hits[..., None] - right[:, :, groups].sum((3, 4))
    total = [sum(map(int, row)) for row in work]
    paths, comparisons = {}, {}
    for arm in range(9):
        new = int(extra[arm].sum())
        newly_right = (right[:, arm] & extra[arm]).sum((1, 2))
        fixed = (right[:, arm] & ~right[:, 0]).sum((1, 2))
        lost = (~right[:, arm] & right[:, 0]).sum((1, 2))
        vs_base = remaining[:, arm] - remaining[:, 0]
        paths[str(arm)] = {
            "exits": int(stop[arm].sum()),
            "additionalExits": new,
            "additionalPairs": new // 2,
            "newCorrect": newly_right.tolist(),
            "newWrong": (new - newly_right).tolist(),
            "marginalAccuracy": (newly_right / new).tolist() if new else [None, None],
            "fixed": fixed.tolist(),
            "lost": lost.tolist(),
            "unchanged": (2 * n - fixed - lost).tolist(),
            "hits": hits[:, arm].tolist(),
            "both": both[:, arm].tolist(),
            "tokenLayers": total[arm],
            "leaveOneOutMin": vs_base.min(axis=1).tolist(),
            "leaveOneOutMax": vs_base.max(axis=1).tolist(),
        }
        if arm == PRIMARY:
            continue
        delta = remaining[:, PRIMARY] - remaining[:, arm]
        changed = pred[:, PRIMARY] != pred[:, arm]
        repaired = changed & right[:, PRIMARY]
        broken = changed & ~right[:, PRIMARY]
        comparisons[str(arm)] = {
            "margin": (hits[:, PRIMARY] - hits[:, arm]).tolist(),
            "changedCount": changed.sum((1, 2)).tolist(),
            "fixedCount": repaired.sum((1, 2)).tolist(),
            "lostCount": broken.sum((1, 2)).tolist(),
            "changed": [np.argwhere(mask).tolist() for mask in changed],
            "fixed": [np.argwhere(mask).tolist() for mask in repaired],
            "lost": [np.argwhere(mask).tolist() for mask in broken],
            "leaveOneOut": delta.tolist(),
            "leaveOneOutMin": delta.min(axis=1).tolist(),
            "leaveOneOutMax": delta.max(axis=1).tolist(),
        }
    useful = (
        total[PRIMARY] < total[0]
        and not (right[:, 0] & ~right[:, PRIMARY]).any()
        and (hits[:, PRIMARY, None] > hits[:, [0, 6]]).all()
        and (remaining[:, PRIMARY, None] > remaining[:, [0, 6]]).all()
    )
    unique = useful and (hits[:, PRIMARY, None] > hits[:, [4, 8]]).all()
    return {
        "pairs": n,
        "fallbacks": list(FALLBACKS),
        "primary": PRIMARY,
        "situations": ids.tolist(),
        "paths": paths,
        "relative_to": comparisons,
        "sameAs4": np.array_equal(pred[:, PRIMARY], pred[:, 4]),
        "useful": bool(useful),
        "unique": bool(unique),
    }
