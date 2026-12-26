"""Audit block-local role caches and GB10 costs for one frozen initialization."""

import numpy as np
import rtm_repair_memodayjoule_cost as joule
from rtm_repair_memodayprofile_verify import _integers, _percentile


def _counts(raw, key, shape, stop):
    value = _integers(raw[key], shape, stop)
    if value.dtype != np.int64:
        raise ValueError(f"Expected int64 counts for {key}")
    return value


def _budget(raw):
    if _integers(raw["calls"], (), 2**31) != 36 * 4 * 8 * 2:
        raise ValueError("Every request including warmups needs two SQL reads")
    miss = np.asarray(raw["miss"])
    if miss.shape != (32, 4, 8) or miss.dtype != bool:
        raise ValueError("Expected one Boolean miss per request and reader")
    if (
        not miss[::8, :, 0].all()
        or not np.array_equal(miss[:, 0], miss[:, 2])
        or (miss[:, 0] & ~miss[:, 1]).any()
        or not miss[:, 3].all()
    ):
        raise ValueError("Inconsistent first arrivals or cache resets")
    counts = miss.sum(axis=2)
    running = counts.reshape(4, 8, 4).cumsum(axis=1)
    if (running[:, -1] != [16, 32, 16, 64]).any():
        raise ValueError("Wrong number of distinct pairs per 64-request block")

    # A key retains a float32 margin and two, one, or zero directional states.
    state = int(_counts(raw, "stateBytes", (), 2**31))
    cache = _counts(raw, "cache", (32, 4), 2**40)
    sizes = [4 + 2 * state, 4 + state, 4, 0]
    if not state or not np.array_equal(cache, running.reshape(32, 4) * sizes):
        raise ValueError("Wrong cache payload before end-of-block eviction")

    forwards = _counts(raw, "forwards", (32, 4), 17)
    tokens = _counts(raw, "tokenCount", (32, 4), 2**31)
    # Each miss encodes two nonempty views in length groups of at most eight.
    views = 2 * counts
    if (
        (8 * forwards < views).any()
        or (forwards > views).any()
        or (tokens < views).any()
        or (tokens[views == 0] != 0).any()
    ):
        raise ValueError("Backbone work does not match the misses")
    for values in (forwards, tokens):
        if (
            not np.array_equal(values[:, 0], values[:, 2])
            or (values[:, 0] > values[:, 1]).any()
            or (values[:, 1] > values[:, 3]).any()
        ):
            raise ValueError("Inconsistent paired encoding workloads")
    # Each pair occurs twice per orientation. Reversal preserves total length.
    totals = tokens.reshape(4, 8, 4).sum(axis=1)
    if (totals != totals[:, :1] * [1, 2, 1, 4]).any():
        raise ValueError("Token totals must account for both orientations twice")


def summarize(raw, target, parity):
    out = joule.summarize(raw, target, parity, budget=_budget)
    out["medianMs"] = np.median(raw["time"][:, :, 0], axis=0)
    out["cacheBytes"] = raw["cache"].max(axis=0)
    return out


def recount(raw, target, parity):
    out = joule.recount(raw, target, parity, budget=_budget)
    out["medianMs"] = _percentile(raw["time"][:, :, 0], 0.5)
    # Each block grows monotonically until the snapshot preceding eviction.
    out["cacheBytes"] = np.max(raw["cache"][7::8], axis=0)
    return out
