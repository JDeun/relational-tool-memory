"""R8598/99. Paired costs of grouping or splitting two views of every request."""

from collections import Counter
from math import fsum

import numpy as np
from rtm_repair_memodayprofile_data import schedule
from rtm_repair_memodayprofile_verify import _integers, _percentile

COMPARISONS = ((1, 0), (3, 2), (2, 0), (3, 1))
SEED = 859805
# Frozen limit in rtm_repair_memomatrix_live._batches, checked against the
# actual generator in tests. Replaying a saved run needs no torch import.
_BATCH = 8


def _counts(lengths):
    """Each distinct token length starts its own series of unpadded calls."""

    def count(items):
        return sum((n + _BATCH - 1) // _BATCH for n in Counter(items).values())

    result = []
    for batch in lengths.reshape(32, 8, 2):
        grouped = count(batch.ravel())
        split = sum(count(view) for view in batch.T)
        result.append([grouped, split, grouped, split])
    return np.array(result)


def _inputs(raw, target, parity):
    target = _integers(target, (256, 32), 8)
    pred = _integers(raw["timedPred"], (32, 4, 8), 8)
    order = _integers(raw["timedOrder"], (32, 8), 32)
    plan = _integers(raw["plan"], (32, 4), 4)
    rng = np.random.default_rng(858404)
    if not np.array_equal(
        order.ravel(), rng.permutation(np.arange(256) % 32)
    ) or not np.array_equal(plan, schedule(rng, 32)):
        raise ValueError("Unexpected request order or reader rotation")
    calls = _integers(raw["calls"], (), 2**31)
    if calls != 36 * 4 * 8 * 2:
        raise ValueError("Expected two SQL reads per request including warmups")
    lengths = raw["lengths"]
    if lengths.shape != (256, 2) or lengths.dtype != np.int64 or (lengths <= 0).any():
        raise ValueError("Expected two positive unpadded lengths per request")
    forwards = _integers(raw["forwards"], (32, 4), 17)
    if not np.array_equal(forwards, _counts(lengths)):
        raise ValueError("Model calls differ from the per-length packing schedule")
    if parity.shape != (4,) or parity.dtype != bool:
        raise ValueError("Expected decision parity by reader")
    time = raw["time"]
    if (
        time.shape != (32, 4, 4)
        or time.dtype != np.float64
        or not np.isfinite(time).all()
        or (time < 0).any()
        or (time[:, :, 0] == 0).any()
        or (time[:, :, 2] > time[:, :, 3]).any()
        or (time[:, :, 2:] != np.floor(time[:, :, 2:])).any()
    ):
        raise ValueError("Invalid timing or CUDA memory record")
    return time, pred, order, target


def _change(totals):
    arm, reference = zip(*COMPARISONS, strict=True)
    return 100 * (totals[..., arm] - totals[..., reference]) / totals[..., reference]


def summarize(raw, target, parity):
    """Request rates count 256 answers. Latency percentiles cover 32 batches."""
    time, pred, order, target = _inputs(raw, target, parity)
    wall, cpu, increment, peak = np.moveaxis(time, -1, 0)
    answers = target[np.arange(256).reshape(32, 8), order]
    hits = (pred == answers[:, None, :]).sum(axis=(0, 2))
    total = wall.sum(0)
    p50, p95 = np.percentile(wall, (50, 95), axis=0)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    changes = _change(wall[draws].sum(axis=1))
    interval = np.quantile(changes, (0.025, 0.975), axis=0).T
    threshold = np.abs(_change(np.rint(total * 1e6))) > 5
    eligible = parity[np.asarray(COMPARISONS)].all(axis=1)
    out = {
        "wallSum": total,
        "p50": p50,
        "p95": p95,
        "rps": 256000 / total,
        "cpuMs": cpu.mean(0) / 8,
        "peakMiB": peak.max(0) / 2**20,
        "incrementMiB": increment.max(0) / 2**20,
        "hits": hits,
        "correctPerSecond": hits * 1000 / total,
        "valid": parity.copy(),
        "calls": np.asarray(raw["calls"]).copy(),
        "forwards": raw["forwards"].sum(axis=0, dtype=np.int64),
        "change": _change(total),
        "interval": interval,
        "eligible": eligible,
        "clear": eligible & threshold & ((interval[:, 0] > 0) | (interval[:, 1] < 0)),
    }
    audit = recount(raw, target, parity)
    for k, v in out.items():
        if v.dtype.kind == "f":
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite cost statistic")
            np.testing.assert_allclose(v, audit[k], rtol=1e-12, atol=1e-10, err_msg=k)
        else:
            np.testing.assert_array_equal(v, audit[k], err_msg=k)
    return out


def recount(raw, target, parity):
    """Use sorted length runs, individual answer lookups and draw multiplicities."""
    time, pred, order, target = _inputs(raw, target, parity)
    batches = raw["lengths"].reshape(32, 8, 2)
    grouped = np.sort(batches.reshape(32, 16), axis=1)
    # A group starts every time a new length appears or after eight matches.
    new = np.ones_like(grouped, dtype=bool)
    new[:, 1:] = np.diff(grouped, axis=1) != 0
    new[:, 8:] |= (grouped[:, 8:] == grouped[:, :-8]) & new[:, :8]
    joint = new.sum(axis=1)
    split = 2 + (np.diff(np.sort(batches, axis=1), axis=1) != 0).sum(axis=(1, 2))
    counts = np.column_stack((joint, split, joint, split))
    np.testing.assert_array_equal(counts, raw["forwards"])
    wall = time[:, :, 0]
    total = np.array([fsum(x) for x in wall.T])
    hits = np.zeros(4, dtype=np.int64)
    for i, row in enumerate(order):
        for j, o in enumerate(row):
            hits += pred[i, :, j] == target[8 * i + j, o]
    draws = np.random.default_rng(859805).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(d, minlength=32) for d in draws])
    totals = np.vstack((total, weights @ wall))
    left, right = [1, 3, 2, 3], [0, 2, 0, 1]
    changes = 100 * (totals[:, left] / totals[:, right] - 1)
    lo, hi = (_percentile(changes[1:], q) for q in (0.025, 0.975))
    eligible = parity[left] & parity[right]
    ns = np.array([round(v * 1e6) for v in total])
    large = 20 * abs(ns[left] - ns[right]) > ns[right]
    return {
        "wallSum": total,
        "p50": _percentile(wall, 0.5),
        "p95": _percentile(wall, 0.95),
        "rps": 256 / (total / 1000),
        "cpuMs": np.array([fsum(x) for x in time[:, :, 1].T]) / 256,
        "peakMiB": np.max(time[:, :, 3], axis=0) / 1048576,
        "incrementMiB": np.max(time[:, :, 2], axis=0) / 1048576,
        "hits": hits,
        "correctPerSecond": (hits / 256) * (256000 / total),
        "valid": parity.copy(),
        "calls": np.array(2304),
        "forwards": counts.sum(0),
        "change": changes[0],
        "interval": np.column_stack((lo, hi)),
        "eligible": eligible,
        "clear": eligible & large & ((lo > 0) | (hi < 0)),
    }
