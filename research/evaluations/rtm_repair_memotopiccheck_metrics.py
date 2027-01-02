"""R8096. Score eight actual rechecks across frozen actions and selectors."""

from math import comb

import numpy as np


def _tail(failures, hits):
    """Uniformly draw eight of 32 providers without replacement."""
    numerator = sum(
        comb(failures, k) * comb(32 - failures, 8 - k) for k in range(hits, 9)
    )
    return numerator / comb(32, 8)


def evaluate(d, x, receipt):
    action, selected = x["action"], x["selected"]
    if (
        action.shape != (2, 32, 4, 15, 2)
        or action.dtype.kind not in "iu"
        or not np.isin(action[..., 0], (0, 1)).all()
        or not np.isin(action[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected fifteen valid actions per ambiguous request")
    if (
        selected.shape != (2, 32, 7)
        or selected.dtype.kind != "b"
        or not (selected.sum(1) == 8).all()
        or receipt.shape != selected.shape
        or receipt.dtype.kind != "i"
        or not (receipt[~selected] == -1).all()
        or not np.isin(receipt[selected], (0, 1)).all()
    ):
        raise ValueError("Expected eight binary receipts per selector and -1 elsewhere")

    rows = np.arange(256, 512).reshape(32, 8)[:, 4:]
    preferred = d["keys"][rows, 3]
    if (
        not np.isin(preferred, (0, 1)).all()
        or not (preferred == preferred[:, :1]).all()
    ):
        raise ValueError("Expected one public lane preference per provider")
    # Row order is first request, second request, repeated with cards swapped.
    first = np.array([True, False, True, False])
    quantity = np.where(first, 6 + receipt[..., None], 7 - receipt[..., None])
    updated = np.stack(
        (np.broadcast_to(preferred[:, None, :], quantity.shape), quantity), -1
    )
    original = action[:, :, None]
    target = d["target"][rows]
    base = (action == target[None, :, :, None, :]).all((2, 4))

    def repaired(mask):
        revised = np.where(mask[..., None, None], updated[..., None, :], original)
        return (revised == target[None, :, None, :, None, :]).all((3, 5))

    full = repaired(selected[..., None])
    partial = repaired(selected[..., None] & first)
    # The registered deterministic recheck resolves both requests. Each failed
    # provider has marginal inclusion probability 8/32 under a uniform draw.
    failures = ~base
    expectation = base.sum(1) + (8 / 32) * failures.sum(1)
    hits = (failures[:, :, 0] & selected[:, :, 0]).sum(1)
    p = np.array([_tail(int(failures[i, :, 0].sum()), int(hits[i])) for i in range(2)])
    successes = full[..., 0].sum(1)
    # Selector six is the seeded random draw, outside the five signal controls.
    passed = (
        (successes[:, 0] >= successes[:, 1:6].max(1) + 2)
        & (successes[:, 0] >= expectation[:, 0] + 2)
        & (p <= 0.025)
    )
    return {
        "base": base,
        "full": full,
        "partial": partial,
        "expectation": expectation,
        "p": p,
        "pass": passed,
    }
