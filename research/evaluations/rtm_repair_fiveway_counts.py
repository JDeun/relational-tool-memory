"""R7296. Count signed credits per slot and select gains without each held panel."""

import numpy as np
from rtm_repair_queryfit_counts import _weights

# Gain 2 is fourth and gain 1 is third in the row-major 9 by 9 grid.
_FIXED = 4 + 3 * 9 + 2


def _choose(scores):
    """Select separately for each condition, held panel and backbone."""
    out = np.empty((3, 5, 2), np.int64)
    group = np.empty((3, 5, 8, 2, 6))
    group[..., :5] = scores[..., [0, 1, 2, _FIXED, 3]]
    for condition, panel, model in np.ndindex(out.shape):
        by_panel = scores[condition, :, :, model, 4:]
        train = by_panel[np.arange(5) != panel].mean(axis=(0, 1))
        chosen = np.flatnonzero(train.max() - train <= 1e-12)[0]
        out[condition, panel, model] = chosen
        group[condition, panel, :, model, 5] = by_panel[panel, :, chosen]
    return group, out


def reduce_votes(index, f, mass):
    """Check five panels under clean, untested and corrected record assignments."""
    index = np.asarray(index)
    raw, state, calls = (np.asarray(f[k]) for k in ("raw", "state", "calls"))
    if (
        index.shape != (5, 128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[..., 0], range(8)).all()
        or not np.isin(index[..., 1:], (0, 1)).all()
        or raw.shape != (5, 2, 4, 128, 85)
        or raw.dtype.kind != "i"
        or raw.min() < -1
        or raw.max() > 1
        or state.shape != (5, 17, 4, 2, 2, 2, 16)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
        or calls.shape != state.shape
        or calls.dtype.kind not in "iu"
        or not np.isin(calls, (0, 1, 2)).all()
    ):
        raise ValueError("Invalid votes, tickets or inspection paths")
    w = _weights(mass)
    # Initial orientation is the axis after the calibration count.
    initial = np.indices(state.shape[1:-1])[1].ravel()
    scores = np.zeros((3, 5, 8, 2, 85))
    stats = np.empty((5, 3))
    for panel in range(5):
        op, language, side = index[panel].astype(np.int64).T
        slot = 2 * op + language
        if not (np.bincount(slot, minlength=16) == 8).all():
            raise ValueError("Expected eight questions per operation and language")
        final = state[panel].reshape(-1, 16)
        stats[panel] = (
            w @ (final == 0).mean(1),
            w @ (final != initial[:, None]).mean(1),
            32 + w @ calls[panel].reshape(-1, 16).sum(1),
        )
        for s in range(16):
            take = slot == s
            # Count correct votes twice, ties once. Divide by 32 for the
            # complete operation, which combines two eight-question slots.
            credit = 1 + raw[panel][:, :, take] * (1 - 2 * side[take, None])
            counts = credit.sum(axis=2)
            block = scores[:, panel, s // 2]
            block[0] += counts[:, 0] / 32
            block[1] += (7 * counts[:, 0] + counts[:, 1:].sum(1)) / 320
            block[2] += np.einsum("p,mpc->mc", w, counts[:, final[:, s]]) / 32
    group, chosen = _choose(scores)
    return {"group": group, "chosen": chosen, "stats": stats}
