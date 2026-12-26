"""R9633. Independently route the shared and directional components."""

import numpy as np
from rtm_repair_memodaycausewrite_decisions import masks as prior_masks


def _probability(p, shape):
    if p.shape != shape or p.dtype != np.float64 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected finite FP64 relevance probabilities")


def paths(original, common, prob):
    """Use each reader's unedited middle score for unresolved sources."""
    _probability(prob, (16, 16))
    for grid, shape in ((original, (24, 3, 3, 16, 16)), (common, (3, 6, 16, 16))):
        if (
            grid.shape != shape
            or grid.dtype != np.float32
            or not np.isfinite(grid).all()
        ):
            raise ValueError("Invalid reader grid")
    out = original.copy()
    keep = prob >= 0.5
    for bank, sign in np.ndindex(3, 3):
        for reader, arm in enumerate((0, 3, 4, 5, 6, 7)):
            score = original[arm, bank, sign]
            shared = score if sign == 1 else common[bank, reader]
            out[arm, bank, sign] = np.where(keep, score, shared)
            if arm == 0:
                out[1, bank, sign] = shared
                out[8, bank, sign] = np.where(keep, score, original[2, bank, sign])
                out[23, bank, sign] = prob * score.astype(float) + (
                    1 - prob
                ) * shared.astype(float)
    out[9] = original[0]
    out[10] = out[12] = out[0, 2]
    out[11] = out[0, [1, 0, 2]]
    out[13] = out[0, :, ::-1]
    out[20:22] = original[3:5]
    out[22] = out[1, 2]
    return out


def masks(gain, ci, restored):
    """Retain the three existing eight-hit requirements, test separation at one."""
    result = prior_masks(gain, ci, restored)
    del result["conditioned"]
    eligible = (gain[:, 0] >= 1) & (ci[:, 0, :, 0] > 0) & (gain[:, 1] >= -1)
    result["separated"] = bool(restored) & eligible[:, [1, 8, 9]].all(axis=1)
    return result


def accuracy(prob, labels):
    """All, ordinary and rephrased questions, pooling both domains equally."""
    _probability(prob, (2, 16, 16))
    if labels.shape != (16, 16, 2) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected two binary endpoint labels per question")
    different = np.logical_xor(labels[..., 0], labels[..., 1])
    correct = ((prob >= 0.5) == different).reshape(2, 2, 2, 4, 16)
    by_half = correct.mean(axis=(1, 3, 4))
    return np.column_stack((correct.mean(axis=(1, 2, 3, 4)), by_half))
