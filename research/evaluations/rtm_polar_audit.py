"""Paired finite-sample test on event signs from matched release descriptions."""

from math import comb

import numpy as np


def check(events):
    """Compare positive to negative wording, counting each situation just once."""
    x = np.asarray(events)
    if x.shape != (2, 2, 3, 48) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError(
            "Expected finite event scores for two models, two styles, three memories and 48 situations"
        )
    hits = (x > 0).sum(-1)
    pos, neg = x[:, 0], x[:, 1]
    discordant = np.stack(
        (
            ((pos > 0) & (neg < 0)).sum(-1),
            ((pos < 0) & (neg > 0)).sum(-1),
        ),
        axis=-1,
    )
    p = np.empty((2, 3), dtype=float)
    for index in np.ndindex(p.shape):
        win, loss = map(int, discordant[index])
        n = win + loss
        # Include the observed count. With no discordances, the sole possible
        # null outcome is zero wins and the one-sided tail has mass one.
        p[index] = sum(comb(n, k) for k in range(win, n + 1)) / (1 << n)
    return {
        "eventHits": hits,
        "ties": (x == 0).sum(-1),
        "bothMiss": ((x[:, :, 1] < 0) & (x[:, :, 2] < 0)).sum(-1),
        "discordant": discordant,
        "p": p,
        "confirmed": (hits[:, 0, 0] - hits[:, 1, 0] >= 12) & (p[:, 0] < 0.025),
    }
