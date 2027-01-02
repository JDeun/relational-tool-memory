"""R7329. Independent per-operation tally of origin corrections and direct votes."""

import numpy as np


def _transitions(state, p):
    # Reconstruct the count distribution from the other fifteen slots.
    mismatch = 0.2 + 0.4 * (1 - p)
    counts = np.ones(1)
    for _ in range(15):
        counts = np.convolve(counts, [1 - mismatch, mismatch])
    final = np.zeros((16, 8, 4))
    edits = np.zeros((16, 8))
    codes = np.eye(4)
    for k, w, v, b in np.ndindex(16, 4, 2, 2):
        prior = p if w == 0 else (1 - p) / 3
        weight = counts[k] * prior * 0.5 * (0.2 if b else 0.8)
        after = state[k, w, v, b]
        final += weight * codes[after]
        edits += weight * (after != w)
    return final, edits.mean(0)


def reduce_votes(index, raw, state):
    """Group paired language slots after integrating each slot's inspections."""
    index, raw, state = map(np.asarray, (index, raw, state))
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or raw.shape != (4, 128, 250)
        or not np.isin(raw, (-1, 0, 1)).all()
        or state.shape != (16, 4, 2, 2, 16, 8)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
    ):
        raise ValueError("Invalid ticket index, votes, or inspection states")
    slot = 2 * index[:, 0] + index[:, 1]
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Expected eight tickets per slot")
    target = np.where(index[:, 2] == 0, 1, -1)[None, :, None]
    credit = np.where(raw == 0, 0.5, raw == target)
    scores = np.stack([credit[:, slot == s].mean(1) for s in range(16)])
    groups, clean, edit = [], [], []
    for p in (0.25, 0.5, 0.7, 0.95):
        final, changed = _transitions(state, p)
        by_slot = final @ scores
        groups.append((by_slot[::2] + by_slot[1::2]) / 2)
        clean.append(final[..., 0].mean(0))
        edit.append(changed)
    return {
        "groups": np.stack(groups),
        "clean": np.stack(clean),
        "edit": np.stack(edit),
    }
