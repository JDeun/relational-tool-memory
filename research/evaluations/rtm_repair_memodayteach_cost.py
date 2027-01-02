"""Audit three matched one-view readers against the grouped two-view teacher."""

import numpy as np
import rtm_repair_memodayjoule_cost as joule
from rtm_repair_memodayprofile_verify import _integers


def _budget(raw):
    mask = raw["timedMask"]
    if (
        mask.shape != (32, 4, 8)
        or mask.dtype != bool
        or mask[:, :3].any()
        or not mask[:, 3].all()
    ):
        raise ValueError("Only the paired teacher may read every second view")
    counts = _integers(raw["secondCount"], (4,), 289)
    calls = _integers(raw["calls"], (), 2**31)
    if calls != 36 * 4 * 8 * 2 or not np.array_equal(counts, [0, 0, 0, 288]):
        raise ValueError("SQL and second-view totals must include the four warmups")

    forwards = _integers(raw["forwards"], (32, 4), 17).astype(np.int64, copy=False)
    tokens = _integers(raw["tokenCount"], (32, 4), 2**31).astype(np.int64, copy=False)
    if any((x[:, :3] != x[:, :1]).any() for x in (tokens, forwards)):
        raise ValueError("One-view readers require identical workloads in each batch")
    # The teacher pools 16 sequences by length, up to eight per forward.
    # Adding a view can fill an existing batch or require one extra call.
    single, paired = forwards[:, 0], forwards[:, 3]
    if (
        (single < 1).any()
        or (single > 8).any()
        or (paired < np.maximum(2, single)).any()
        or (paired > single + 8).any()
    ):
        raise ValueError("Impossible backbone call counts")
    if (tokens[:, 0] < 8).any() or (tokens[:, 3] < tokens[:, 0] + 8).any():
        raise ValueError("Each encoded view requires at least one token")


def summarize(raw, target, parity):
    return joule.summarize(raw, target, parity, budget=_budget)


def recount(raw, target, parity):
    return joule.recount(raw, target, parity, budget=_budget)
