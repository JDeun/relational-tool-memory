"""Leave one tool out of all readouts, residual factors and direction estimates."""

import numpy as np
from rtm_repair_memodaydory_ladder_bridge import fit as bridge_fit
from rtm_repair_memodaydory_recap_fit import balanced
from rtm_repair_memodaydory_site_fit import _unit

SITES = (5, 6, 11, 12, 13)


def _directions(unit, labels):
    """Center within each tool and language before splitting relation classes."""
    centered = unit - unit.mean(axis=(1, 3), keepdims=True)
    same = labels[..., :1] == labels[..., 1:]
    directions = np.zeros((2, unit.shape[-1]), dtype=np.float32)
    for i, group in enumerate((same, ~same)):
        positive = labels & group
        negative = ~labels & group
        if positive.any() and negative.any():
            directions[i] = (
                centered[positive].mean(axis=0) - centered[negative].mean(axis=0)
            ) / 2
    return directions


def fold(h, y, t):
    """Fit on seven tools. Axes after layer are tool, context, language, setting, width."""
    if (
        not isinstance(h, np.ndarray)
        or h.ndim != 6
        or h.shape[:-1] != (len(SITES), 8, 6, 2, 2)
        or not h.shape[-1]
        or h.dtype != np.float32
        or not np.isfinite(h).all()
        or not isinstance(y, np.ndarray)
        or y.shape != (8, 6, 2)
        or y.dtype != np.bool_
        or type(t) is not int
        or t not in range(8)
    ):
        raise ValueError(
            "Expected five aligned FP32 sites, binary outcomes and one held tool"
        )
    keep = np.arange(8) != t
    width = h.shape[-1]
    labels = np.broadcast_to(y[keep, :, None, :], (7, 6, 2, 2))
    reads, directions = [], []
    for i, site in enumerate(SITES):
        unit = _unit(h[i, keep].astype(np.float64))
        reads.append(balanced(unit.reshape(-1, width), labels.ravel()))
        if site in (5, 12):
            directions.append(_directions(unit, labels))
    return {
        **bridge_fit(
            h[SITES.index(6), keep].reshape(-1, width),
            h[SITES.index(12), keep].reshape(-1, width),
        ),
        "read": np.stack(reads),
        "direction": np.stack(directions),
    }
