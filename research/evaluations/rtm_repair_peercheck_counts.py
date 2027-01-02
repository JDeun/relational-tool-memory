"""R7323. Independent counts for eight peer inspection strategies."""

import numpy as np


def _transitions(state, p):
    # Only the other fifteen slots contribute to the mismatch count.
    mismatch = 0.2 + 0.4 * (1 - p)
    counts = np.ones(1)
    for _ in range(15):
        counts = np.convolve(counts, [1 - mismatch, mismatch])
    final = np.zeros((7, 16, 8, 4))
    edit = np.zeros((7, 16, 8))
    codes = np.eye(4)
    for k, w, v, b in np.ndindex(16, 4, 2, 2):
        prior = p if w == 0 else (1 - p) / 3
        weight = counts[k] * prior * 0.5 * (0.2 if b else 0.8)
        end = state[:, k, w, v, b]
        final += weight * codes[end]
        edit += weight * (end != w)
    return final, edit.mean(1)


def reduce_votes(index, raw, state):
    """Integrate each strategy in every environment without choosing a prior."""
    index, raw, state = map(np.asarray, (index, raw, state))
    if (
        index.shape != (7, 128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[..., 0], range(8)).all()
        or not np.isin(index[..., 1:], (0, 1)).all()
        or raw.shape != (7, 2, 4, 128, 85)
        or not np.isin(raw, (-1, 0, 1)).all()
        or state.shape != (7, 16, 4, 2, 2, 16, 8)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
    ):
        raise ValueError("Invalid ticket index, votes, or inspection states")
    slot = 2 * index[..., 0] + index[..., 1]
    if not (np.sort(slot, axis=1) == np.repeat(np.arange(16), 8)).all():
        raise ValueError("Expected eight tickets per slot")

    target = np.where(index[..., 2] == 0, 1, -1)[:, None, None, :, None]
    credit = np.where(raw == 0, 0.5, raw == target)
    order = np.argsort(slot, axis=1)[:, None, None, :, None]
    sorted_credit = np.take_along_axis(credit, order, axis=3)
    scores = sorted_credit.reshape(7, 2, 4, 16, 8, 85).mean(4)
    accuracy, clean, edit = [], [], []
    for p in (0.25, 0.5, 0.7, 0.95):
        final, changed = _transitions(state, p)
        accuracy.append(np.einsum("psao,pmosr->pamr", final, scores) / 16)
        clean.append(final[..., 0].mean(1))
        edit.append(changed)
    return {
        "accuracy": np.stack(accuracy),
        "clean": np.stack(clean),
        "edit": np.stack(edit),
    }
