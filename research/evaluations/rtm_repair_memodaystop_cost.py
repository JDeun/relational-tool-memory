"""Audit the measured costs of skipping second reads below the gain cutoff."""

import numpy as np
import rtm_repair_memodayjoule_cost as joule
from rtm_repair_memodayprofile_verify import _integers


def _budget(raw):
    """Check variable, one-pass and fixed-two controls against the same inputs."""
    mask = raw["timedMask"]
    if mask.shape != (32, 4, 8) or mask.dtype != bool:
        raise ValueError("Expected eight second-view flags per arm and batch")
    reads = mask.sum(2)
    if (reads[:, :2] > 2).any() or reads[:, 2].any() or (reads[:, 3] != 2).any():
        raise ValueError("Invalid second-view budget")
    if (mask[:, 0] & ~mask[:, 3]).any():
        raise ValueError("Thresholding may only remove fixed-two internal reads")

    counts = _integers(raw["secondCount"], (4,), 73)
    calls = _integers(raw["calls"], (), 2**31)
    if calls != 36 * 4 * 8 * 2 or not np.array_equal(
        counts, reads.sum(0) + reads[:4].sum(0)
    ):
        raise ValueError("SQL and second-view totals must include the warmup prefix")

    forwards = _integers(raw["forwards"], (32, 4), 11).astype(np.int64, copy=False)
    tokens = _integers(raw["tokenCount"], (32, 4), 2**31).astype(np.int64, copy=False)
    single = forwards[:, 2]
    if ((single < 1) | (single > 8)).any() or (tokens[:, 2] < 8).any():
        raise ValueError("Impossible first-pass workload")
    if ((forwards - single[:, None] > 0) != (reads > 0)).any():
        raise ValueError("Second views require a separate model call")

    # For each ordered pair A ⊆ B, each added view costs at least one token
    # and at most one forward. Equal masks impose both directions, including
    # the empty mask of the single-pass control.
    subset = (~mask[:, :, None, :] | mask[:, None, :, :]).all(3)
    added = reads[:, None, :] - reads[:, :, None]
    dt = tokens[:, None, :] - tokens[:, :, None]
    df = forwards[:, None, :] - forwards[:, :, None]
    if (subset & ((dt < added) | (df < 0) | (df > added))).any():
        raise ValueError("Second-view counts contradict the selected rows")


def summarize(raw, target, parity):
    return joule.summarize(raw, target, parity, budget=_budget)


def recount(raw, target, parity):
    return joule.recount(raw, target, parity, budget=_budget)
