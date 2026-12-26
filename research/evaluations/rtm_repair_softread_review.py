"""R7266. Rebuild posterior votes one ticket and one possible record at a time."""

import numpy as np

_PATH = (17, 4, 2, 2, 2)
_GAIN = (0, 0.5, 1, 2, 4, 8, 16, 32, 64)
_EPS = 1e-12


def review(slot, prob, state, margins, off, d, e):
    """Return the five internal and two sets of 81 direct votes for each path."""
    slot, prob, state, margins, off, d, e = map(
        np.asarray, (slot, prob, state, margins, off, d, e)
    )
    if (
        slot.shape != (128,)
        or slot.dtype.kind not in "iu"
        or not np.isin(slot, range(16)).all()
        or state.shape != (*_PATH, 16)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
    ):
        raise ValueError("Invalid ticket slots or hard corrections")
    if (
        prob.shape != (*_PATH, 16, 4)
        or prob.dtype.kind != "f"
        or not ((prob >= 0) & (prob <= 1)).all()
        or (abs(prob.sum(axis=-1, dtype=float) - 1) > _EPS).any()
    ):
        raise ValueError("Expected four posterior probabilities per slot and path")
    if (
        margins.shape != (2, 4, 128)
        or off.shape != (128,)
        or d.shape != (4, 128)
        or e.shape != (4, 128)
        or any(
            x.dtype.kind not in "iuf" or not np.isfinite(x).all()
            for x in (margins, off, d, e)
        )
    ):
        raise ValueError("Invalid model margins or direct evidence")
    margins, off, d, e = (x.astype(float, copy=False) for x in (margins, off, d, e))

    out = np.empty((*_PATH, 128, 167), dtype=np.int8)
    for t, k in enumerate(slot):
        weight = prob[..., k, :].reshape(-1, 4).astype(float, copy=False)
        hard = state[..., k].ravel()
        chosen = weight[np.arange(len(hard)), hard]
        # Accumulate continuous scores before thresholding. Retain only one
        # ticket's floating-point scores, even for the two complete gain grids.
        value = np.zeros((len(hard), 167))
        for s in range(4):
            w = weight[:, s]
            rel, fused = margins[:, s, t]
            bounded = np.tanh(fused / 2)
            value[:, 0] += w * bounded
            value[:, 1] += w * np.tanh(rel / 2)
            value[:, 2] += w * fused
            value[:, 3] += np.where(hard == s, chosen, (1 - chosen) / 3) * bounded
            value[hard == s, 4] = fused
            grid = np.array(
                [off[t] + g * d[s, t] + h * e[s, t] for g in _GAIN for h in _GAIN]
            )
            value[:, 5:86] += w[:, None] * np.tanh(grid / 2)
            value[:, 86:] += w[:, None] * grid
        out[..., t, :] = ((value > _EPS).astype(np.int8) - (value < -_EPS)).reshape(
            *_PATH, 167
        )
    return out
