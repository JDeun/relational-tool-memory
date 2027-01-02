"""R8188–90 sensitivity intervals for crossed streams and wording families."""

import numpy as np
from rtm_repair_memofollowprobe_metrics import _gaps

_DRAWS = 4096


def _multiplicity(draw, size):
    counts = np.zeros((_DRAWS, size), np.float64)
    np.add.at(counts, (np.arange(_DRAWS)[:, None], draw), 1)
    return counts


def cross(actions, truth, group):
    """Return paired percentile intervals only. Preserve the primary decision."""
    if actions.shape != (2, 8192, 2, 2, 2, 23) or actions.dtype.kind != "b":
        raise ValueError("Expected Boolean actions for two strategies and 23 readers")
    if truth.shape != (8192, 2, 2) or truth.dtype.kind != "b":
        raise ValueError("Expected Boolean targets for both times and quantities")
    if (
        group.shape != (8192,)
        or group.dtype.kind not in "iu"
        or (group < 0).any()
        or (group >= 16).any()
    ):
        raise ValueError("Expected wording families numbered 0 through 15")
    cell = (np.arange(8192) // 256) * 16 + group.astype(np.int64, copy=False)
    if not np.all(np.bincount(cell, minlength=512) == 16):
        raise ValueError("Each stream must contain 16 cases per wording family")

    # Reduce time and quantity together. A cell has 16 cases with four
    # decisions each, so its 64 binary successes fit into a single byte.
    hits = (actions == truth[None, ..., None, None]).sum(axis=(2, 3), dtype=np.uint8)
    cells = hits.transpose(1, 0, 2, 3)[cell.argsort()].reshape(512, 16, -1)
    totals = cells.sum(axis=1, dtype=np.float64)

    rng = np.random.default_rng(819006)
    streams = _multiplicity(rng.integers(32, size=(_DRAWS, 32)), 32)
    draw = rng.integers(8, size=(_DRAWS, 2, 8))
    draw[:, 1] += 8
    families = _multiplicity(draw.reshape(_DRAWS, 16), 16)
    gaps = np.empty((_DRAWS, 2, 5))
    # One shared family draw per language spans all streams. Every resample
    # still has 32 * 16 * 64 decisions. All weighted sums are exact in float64.
    for start in range(0, _DRAWS, 512):
        sl = slice(start, start + 512)
        weights = streams[sl, :, None] * families[sl, None, :]
        scores = weights.reshape(-1, 512) @ totals
        gaps[sl] = _gaps(scores.reshape(-1, 2, 2, 23))
    return np.quantile(gaps, (0.025, 0.975), axis=0).transpose(1, 2, 0)
