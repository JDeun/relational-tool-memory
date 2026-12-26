"""R7347. Recount per-ticket decisions across probe, archive and error choices."""

import numpy as np

_EPS = 1e-12


def _passes(selected):
    """Require a gain overall, in every omission and within the loss budget."""
    by_operation = selected.mean((0, 1))
    for i in range(len(by_operation)):
        if np.delete(by_operation, i).mean() <= _EPS:
            return False
    return selected.mean() >= 0.01 - _EPS and selected.mean(2).min() >= -0.01 - _EPS


def reduce_votes(index, chosen, score):
    """Assign half credit to ties before averaging the four possible probe worlds."""
    index, chosen, score = map(np.asarray, (index, chosen, score))
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.array_equal(np.sort(index[:, 0]), np.repeat(np.arange(8), 16))
        or not np.isin(index[:, 1:], (0, 1)).all()
        or chosen.shape != (16,)
        or chosen.dtype.kind not in "iu"
        or not np.isin(chosen, range(4)).all()
        or score.shape != (4, 4, 2, 128, 5)
        or score.dtype.kind not in "iuf"
        or not ((score >= -1) & (score <= 1)).all()
    ):
        raise ValueError(
            "Expected balanced operations, 16 probe choices and bounded scores"
        )

    target = np.where(index[:, 2] == 0, 1, -1)[:, None]
    signed = np.moveaxis(score * target, 3, 0)
    credit = np.where(abs(signed) <= _EPS, 0.5, signed > 0)
    slot = 2 * index[:, 0] + index[:, 1]
    active = credit[np.arange(len(index)), chosen[slot]]
    policies = np.stack((active, credit.mean(1)), -2)
    # Keep the history and swap axes separate until after routing each ticket.
    rates = np.stack([policies[index[:, 0] == g].mean(0) for g in range(8)])
    groups = np.empty((4, 3, 8, 2, 5))
    for i, p in enumerate((0.25, 0.5, 0.70, 0.95)):
        averaged = p * rates[:, 0] + (1 - p) * rates[:, 1:].mean(1)
        for j, error in enumerate((0.05, 0.20, 0.35)):
            groups[i, j] = (1 - error) * averaged[:, 0] + error * averaged[:, 1]

    full = groups[..., 0, 3]
    gaps = np.stack(
        (
            full - groups[..., 0, 2],
            full - groups[..., 1, 3],
            groups[..., 0, 4] - full,
        ),
        -1,
    )
    passed = np.array(
        [
            _passes(gaps[:, :, :6, 0]),
            _passes(gaps[:, :, :6, 1]),
            _passes(gaps[:, :, 6:, 2]),
        ]
    )
    return {"groups": groups, "gaps": gaps, "passed": passed}
