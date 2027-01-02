"""Compare three paired-policy readers with a single-view reader on GB10."""

import numpy as np
import rtm_repair_memodayjoule_cost as joule
from rtm_repair_memodayprofile_verify import _integers, _percentile


def _budget(raw):
    if _integers(raw["calls"], (), 2**31) != 36 * 4 * 8 * 2:
        raise ValueError("Each request including warmups requires two SQL reads")
    forwards = _integers(raw["forwards"], (32, 4), 17)
    tokens = _integers(raw["tokenCount"], (32, 4), 2**31)
    for counts in (forwards, tokens):
        if counts.dtype != np.int64:
            raise ValueError("Expected int64 execution counts")
        if (counts[:, 1:3] != counts[:, :1]).any():
            raise ValueError("Paired readers must encode identical batches")

    # Both views are pooled by token length, at most eight sequences per call.
    # The second view may fill existing groups or add up to eight new groups.
    single, dual = forwards[:, 3], forwards[:, 0]
    if (
        (single < 1).any()
        or (single > 8).any()
        or (dual < np.maximum(2, single)).any()
        or (dual > single + 8).any()
    ):
        raise ValueError("Impossible number of grouped backbone calls")
    if (tokens[:, 3] < 8).any() or (tokens[:, 0] < tokens[:, 3] + 8).any():
        raise ValueError("Each encoded view requires at least one token")


def summarize(raw, target, parity):
    out = joule.summarize(raw, target, parity, budget=_budget)
    out["medianMs"] = np.median(raw["time"][:, :, 0], axis=0)
    return out


def recount(raw, target, parity):
    out = joule.recount(raw, target, parity, budget=_budget)
    out["medianMs"] = _percentile(raw["time"][:, :, 0], 0.5)
    return out
