"""R7350. Independently integrate observed peer categories and corrected votes."""

import numpy as np


def _weights():
    branches = []
    for p in (0.25, 0.50, 0.70, 0.95):
        wrong = (1 - p) / 3
        for e in (0.05, 0.20, 0.35):
            branches.append(np.outer([p, wrong, wrong, wrong], [1 - e, e]))
    return np.stack(branches)


def _peer_law(weights, category, bins):
    # Use the actual category for each slot and branch. An unavailable
    # direction contributes neither a double disagreement nor a split.
    rates = np.stack(
        [
            np.einsum("ewb,swb->es", weights, mask)
            for mask in (
                (category == 0) | (category == 3),
                category == 1,
                category == 2,
            )
        ]
    )
    # Axis one is the omitted slot. Advance all 16 histograms in parallel,
    # copying that slot's previous distribution when it would count itself.
    table = np.zeros((12, 16, 16, 16))
    table[:, :, 0, 0] = 1
    for s in range(16):
        same, both, split = rates[:, :, s, None, None, None]
        new = same * table
        new[:, :, 1:, :] += both * table[:, :, :-1, :]
        new[:, :, :, 1:] += split * table[:, :, :, :-1]
        new[:, s] = table[:, s]
        table = new
    return table[:, :, bins[:, 0], bins[:, 1]]


def _mixture(weights, law, state):
    # Keep the probe bit used in the correction and in the write identical.
    mix = np.zeros((12, 16, 2, 4, 4))
    for h, swap, final in np.ndindex(4, 2, 4):
        mask = state[:, h, swap] == final
        prob = np.einsum("esk,ska->esa", law, mask)
        mix[:, :, swap, final] += weights[:, h, swap, None, None] * prob
    return mix


def reduce_votes(index, raw, f):
    """Return leave-one-slot-out laws, joint mixtures and grouped accuracies."""
    index, raw = np.asarray(index), np.asarray(raw)
    category, bins, state = (
        np.asarray(f[key]) for key in ("category", "bins", "state")
    )
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or raw.shape != (2, 4, 2, 128, 251)
        or not np.isin(raw, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid ticket index or votes")
    slot = 2 * index[:, 0] + index[:, 1]
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Expected eight tickets per slot")
    if (
        category.shape != (16, 4, 2)
        or category.dtype.kind not in "iu"
        or not np.isin(category, range(4)).all()
        or state.shape != (16, 4, 2, 136, 4)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
        or bins.shape != (136, 2)
        or bins.dtype.kind not in "iu"
        or not np.isin(bins, range(16)).all()
        or (bins.sum(1) > 15).any()
        or len(np.unique(bins, axis=0)) != 136
    ):
        raise ValueError("Invalid categories, orientations or peer histogram bins")

    weights = _weights()
    law = _peer_law(weights, category, bins)
    mix = _mixture(weights, law, state)
    correct = np.where(index[:, 2] == 0, 1, -1)[:, None]
    credit = np.where(raw == 0, 0.5, raw == correct)
    groups = np.zeros((2, 12, 8, 4, 251))
    for s in range(16):
        rates = credit[..., slot == s, :].mean(3)
        groups[:, :, s // 2] += np.einsum("ebha,mhbr->mear", mix[:, s], rates) / 2
    return {"law": law, "mix": mix, "groups": groups}
