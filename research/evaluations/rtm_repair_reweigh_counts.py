"""Reconstruct operation scores and credit each path to its final record status."""

import numpy as np
from rtm_repair_softread_counts import counts


def _effects(index, fused, internal, mass):
    # Enumerate independent and repeated errors separately. Each pair of
    # inspections draws its repeat rate jointly with the calibration count.
    error = np.array([0.8, 0.2])
    joint = np.zeros((17, 2, 2))
    for rate, row in zip(np.linspace(0, 1, 5), mass[0], strict=True):
        law = (1 - rate) * np.outer(error, error) + rate * np.diag(error)
        joint += row[:, None, None] * law / 5
    # Both first probes are equally likely. Distribute mass over all tickets.
    initial = np.array([0.7, 0.1, 0.1, 0.1])
    w = (
        joint[:, None, None, :, :, None]
        * initial[None, :, None, None, None, None]
        / 256
    )
    delta = (internal[..., 0] - internal[..., 3]) * (0.5 - index[:, 2])
    result = np.empty((2, 3, 3))
    for status, mask in enumerate((fused == 5, fused >= 7, fused == 6)):
        weights = w * mask
        result[:, status, 0] = weights.sum()
        for j, change in enumerate(delta):
            result[j, status, 1] = (weights * np.maximum(change, 0)).sum()
            result[j, status, 2] = (weights * np.maximum(-change, 0)).sum()
    return result


def reduce_votes(index, stages, raw, mass):
    """Score six internal readers and two external banks per operation and model.

    Effects are unconditional mass, gain and loss by zero, one or two remaining
    errors. The baseline for the change is the always-fused reader.
    """
    index, stages, raw, mass = map(np.asarray, (index, stages, raw, mass))
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or stages.shape != (17, 4, 2, 2, 2, 16, 6)
        or stages.dtype.kind not in "iu"
        or not np.isin(stages, range(13)).all()
        or not np.isin(stages[..., 3], (5, 6, 7, 8)).all()
        or raw.shape != (2, 13, 128, 83)
        or raw.dtype.kind != "i"
        or not np.isin(raw, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid tickets, intervention paths or signed predictions")
    tickets = np.arange(128)
    selected = stages[..., 2 * index[:, 0] + index[:, 1], :]
    votes = np.empty((2, *selected.shape[:-1], 170), np.int8)
    for j, bank in enumerate(raw):
        votes[j, ..., :6] = bank[selected, tickets[:, None], 0]
        votes[j, ..., 6:88] = bank[selected[..., 3], tickets, 1:]
        votes[j, ..., 88:] = bank[selected[..., 0], tickets, 1:]
    groups = counts(index, votes, mass)
    effects = _effects(index, selected[..., 3], votes[..., :6], mass)
    np.testing.assert_allclose(
        effects[..., 1].sum(1) - effects[..., 2].sum(1),
        (groups[..., 0] - groups[..., 3]).mean(0),
        rtol=0,
        atol=1e-12,
    )
    return groups, effects
