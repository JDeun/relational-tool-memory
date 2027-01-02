"""R8605. Matched end-to-end costs with measured token and model-call counts."""

from math import fsum

import numpy as np
from rtm_repair_memodayprofile_data import schedule
from rtm_repair_memodayprofile_verify import _integers, _percentile

COMPARISONS = ((0, 1), (0, 2), (0, 3), (1, 2))
SEED = 860505


def _inputs(raw, target, parity):
    target = _integers(target, (256, 32), 8)
    pred = _integers(raw["timedPred"], (32, 4, 8), 8)
    order = _integers(raw["timedOrder"], (32, 8), 32)
    plan = _integers(raw["plan"], (32, 4), 4)
    count = _integers(raw["secondCount"], (4,), 289)
    calls = _integers(raw["calls"], (), 2**31)
    mask = raw["timedMask"]
    rng = np.random.default_rng(858404)
    if not np.array_equal(
        order.ravel(), rng.permutation(np.arange(256) % 32)
    ) or not np.array_equal(plan, schedule(rng, 32)):
        raise ValueError("Request assignments or reader rotation changed")
    if (
        mask.shape != (32, 4, 8)
        or mask.dtype != bool
        or not (mask.sum(2) == [2, 2, 8, 8]).all()
    ):
        raise ValueError("Invalid second-view mask")
    if calls != 36 * 4 * 8 * 2 or not (count == [72, 72, 288, 288]).all():
        raise ValueError("SQL reads and second views must include four warmups")
    # Each selective path encodes eight first views then two second views.
    # Both grouped controls receive identical sets of 16 unpadded inputs.
    forwards = _integers(raw["forwards"], (32, 4), 17)
    tokens = _integers(raw["tokenCount"], (32, 4), 2**31).astype(np.int64, copy=False)
    if (forwards < 2).any() or (forwards[:, :2] > 10).any():
        raise ValueError("Forward count outside the two-pass or grouped budget")
    if (tokens < [10, 10, 16, 16]).any() or (tokens[:, :2] + 6 > tokens[:, 2:]).any():
        raise ValueError("Every omitted view must account for at least one token")
    same = (mask[:, 0] == mask[:, 1]).all(axis=1)
    for field in (forwards, tokens):
        if (field[:, 2] != field[:, 3]).any() or (
            field[same, 0] != field[same, 1]
        ).any():
            raise ValueError("Identical requested views have inconsistent counts")
    if parity.shape != (4,) or parity.dtype != bool:
        raise ValueError("Expected exact decision and mask parity per reader")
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
    """Per-reader statistics, and change, interval, eligible and clear by comparison.

    Time is ms per batch, CPU ms per request, throughput per second.
    The token and forward totals exclude warmups. SQL and secondCount include them.
    A mismatch leaves descriptive numbers available but vetoes the comparison.
    """
    time, pred, order, target = _inputs(raw, target, parity)
    wall, cpu, increment, peak = np.moveaxis(time, -1, 0)
    answers = target[np.arange(256).reshape(32, 8), order]
    hits = (pred == answers[:, None, :]).sum(axis=(0, 2))
    total = wall.sum(axis=0)
    p50, p95 = np.percentile(wall, (50, 95), axis=0)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    changes = _change(wall[draws].sum(axis=1))
    interval = np.quantile(changes, (0.025, 0.975), axis=0).T
    change = _change(total)
    # Test the strict cutoff in the timer's original units to keep exactly ±5% out.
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
        "calls": raw["calls"].copy(),
        "secondCount": raw["secondCount"].copy(),
        "forwards": raw["forwards"].sum(0, dtype=np.int64),
        "tokenCount": raw["tokenCount"].sum(0, dtype=np.int64),
        "change": change,
        "interval": interval,
        "eligible": eligible,
        "clear": eligible & threshold & ((interval[:, 0] > 0) | (interval[:, 1] < 0)),
    }
    check = recount(raw, target, parity)
    for k, v in out.items():
        if v.dtype.kind == "f":
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite cost statistic")
            np.testing.assert_allclose(v, check[k], rtol=1e-12, atol=1e-10, err_msg=k)
        else:
            np.testing.assert_array_equal(v, check[k], err_msg=k)
    return out


def recount(raw, target, parity):
    """Recompute with draw multiplicities and explicit per-request index pairs."""
    time, pred, order, target = _inputs(raw, target, parity)
    wall = time[:, :, 0]
    total = np.array([fsum(arm) for arm in wall.T])
    hits = np.zeros(4, dtype=np.int64)
    for i, row in enumerate(order):
        for j, o in enumerate(row):
            hits += pred[i, :, j] == target[8 * i + j, o]
    draws = np.random.default_rng(860505).integers(0, 32, (4096, 32))
    counts = np.stack([np.bincount(d, minlength=32) for d in draws])
    totals = np.vstack((total, counts @ wall))
    reference = totals[:, [1, 2, 3, 2]]
    changes = (totals[:, [0, 0, 0, 1]] / reference - 1) * 100
    lo = _percentile(changes[1:], 0.025)
    hi = _percentile(changes[1:], 0.975)
    enabled = parity[[0, 0, 0, 1]] & parity[[1, 2, 3, 2]]
    ns = np.array([round(t * 1e6) for t in total])
    base = ns[[1, 2, 3, 2]]
    diff = abs(ns[[0, 0, 0, 1]] - base)
    return {
        "wallSum": total,
        "p50": _percentile(wall, 0.5),
        "p95": _percentile(wall, 0.95),
        "rps": 256 / (total / 1000),
        "cpuMs": np.array([fsum(arm) for arm in time[:, :, 1].T]) / 256,
        "peakMiB": np.max(time[:, :, 3], axis=0) / 1048576,
        "incrementMiB": np.max(time[:, :, 2], axis=0) / 1048576,
        "hits": hits,
        "correctPerSecond": (hits / 256) * (256000 / total),
        "valid": parity.copy(),
        "calls": np.array(2304),
        "secondCount": np.array([72, 72, 288, 288]),
        "forwards": np.array([sum(map(int, row)) for row in raw["forwards"].T]),
        "tokenCount": np.array([sum(map(int, row)) for row in raw["tokenCount"].T]),
        "change": changes[0],
        "interval": np.column_stack((lo, hi)),
        "eligible": enabled,
        "clear": enabled & (20 * diff > base) & ((lo > 0) | (hi < 0)),
    }
