"""R7215. Independent reconstruction of the two-gain direct reader grid."""

import numpy as np
from rtm_repair_latepair_check import _prefix
from rtm_repair_querybank_check import reconstruct
from rtm_repair_reliant_audit import _vote
from rtm_repair_widefusion_check import extra

_GAINS = (0, 0.5, 1, 2, 4, 8, 16, 32, 64)


def rebuild(data, raw):
    """Return state × gain pair × ticket votes with the episode gain varying fastest."""
    base = _prefix(raw)
    _, u, d, _ = extra(data, base)
    _, agree, _ = reconstruct(
        base["hidden"],
        data["order"],
        data["historyIndex"][:, 3],
        base["labels"][7:11],
        u,
    )
    # The two displays have opposite orientations. Gate the episode read
    # with d, not the older score u used by the early intervention.
    ed = ((agree[..., 0] - agree[..., 1]) / 2) * (1 - np.abs(d))
    neutral = base["logits"][0].astype(np.float64)
    margins = neutral[..., 0] - neutral[..., 1]
    off = margins[:, 0] - margins[:, 1]
    scores = [off + g * d + h * ed for g in _GAINS for h in _GAINS]
    return _vote(np.stack(scores, axis=1))
