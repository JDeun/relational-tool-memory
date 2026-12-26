"""Matched reader costs from four blocks of cumulative GPU energy readings."""

from math import fsum

import numpy as np
from rtm_repair_memodayprofile_verify import _integers, _percentile


def _budget(raw):
    counts = _integers(raw["secondCount"], (4,), 289)
    calls = _integers(raw["calls"], (), 2**31)
    if calls != 36 * 4 * 8 * 2 or not np.array_equal(counts, [72, 72, 0, 288]):
        raise ValueError("SQL and second-view totals must include the four warmups")
    mask = raw["timedMask"]
    if (
        mask.dtype != bool
        or mask.shape != (32, 4, 8)
        or not (mask.sum(2) == [2, 2, 0, 8]).all()
    ):
        raise ValueError("Unexpected number of second views")
    forwards = _integers(raw["forwards"], (32, 4), 17).astype(np.int64, copy=False)
    tokens = _integers(raw["tokenCount"], (32, 4), 2**31).astype(np.int64, copy=False)
    # Arm 2 encodes only the common input. Arms 0 and 1 then launch
    # one or two extra calls for their two chosen rows. Arm 3 packs both
    # views in one pool, with up to eight sequences per model call.
    single = forwards[:, 2]
    extras = forwards[:, :2] - single[:, None]
    if (
        (single < 1).any()
        or (single > 8).any()
        or (extras < 1).any()
        or (extras > 2).any()
        or (forwards[:, 3] < np.maximum(2, single)).any()
        or (forwards[:, 3] > single + 8).any()
    ):
        raise ValueError("Impossible model call counts")
    if (
        (tokens[:, 2] < 8).any()
        or (tokens[:, :2] < tokens[:, 2:3] + 2).any()
        or (tokens[:, :2] + 6 > tokens[:, 3:4]).any()
    ):
        raise ValueError("Missing tokens for a selected or omitted second view")
    same = (mask[:, 0] == mask[:, 1]).all(1)
    if any((x[same, 0] != x[same, 1]).any() for x in (tokens, forwards)):
        raise ValueError("Identical selected views have inconsistent counts")


def _inputs(raw, target, parity, *, budget=_budget):
    target = _integers(target, (256, 32), 8)
    pred = _integers(raw["timedPred"], (32, 4, 8), 8)
    order = _integers(raw["timedOrder"], (32, 8), 32)
    expected = np.random.default_rng(858404).permutation(np.arange(256) % 32)
    if not np.array_equal(order.ravel(), expected):
        raise ValueError("Unexpected order assignment")
    if parity.shape != (4,) or parity.dtype != bool:
        raise ValueError("One parity flag per reader required")
    budget(raw)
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
    plan = _integers(raw["plan"], (4, 4), 4)
    if not np.array_equal(
        plan, np.stack([np.roll([0, 1, 3, 2], -b) for b in range(4)])
    ):
        raise ValueError("Unexpected reader rotation")
    energy, span = raw["mJ"], raw["spanNs"]
    if (
        energy.shape != (4, 4, 2)
        or energy.dtype != np.int64
        or (energy <= 0).any()
        or span.shape != (4, 4)
        or span.dtype != np.int64
        or (span <= 0).any()
    ):
        raise ValueError(
            "Expected integer counter endpoints and positive elapsed nanoseconds"
        )
    # Endpoint columns are in arm order, not execution order. Adjacent
    # counters may be equal between intervals, never within one interval.
    chronological = energy[np.arange(4)[:, None], plan].reshape(16, 2)
    if (chronological[:, 1] <= chronological[:, 0]).any() or (
        chronological[1:, 0] < chronological[:-1, 1]
    ).any():
        raise ValueError("Nonpositive energy increment or cumulative counter rollback")
    # The original wall clock has integer nanosecond resolution.
    elapsed = np.rint(time[:, :, 0] * 1e6).reshape(4, 8, 4).sum(1)
    if (elapsed > span).any():
        raise ValueError("Energy interval shorter than the timed requests")
    return time, pred, order, target


def summarize(raw, target, parity, *, budget=_budget):
    """Time each batch separately, but use complete block spans for GPU power."""
    time, pred, order, target = _inputs(raw, target, parity, budget=budget)
    wall, cpu, inc, peak = np.moveaxis(time, -1, 0)
    gold = target[np.arange(256).reshape(32, 8), order]
    block_hits = (pred == gold[:, None, :]).reshape(4, 8, 4, 8).sum((1, 3))
    hits = block_hits.sum(0)
    if (hits == 0).any():
        raise ValueError(
            "Joules per correct response require at least one correct answer"
        )
    # Subtract before converting to float so a large absolute counter cannot
    # swallow a small difference. Exclude warmups and gaps between arms.
    block_j = (raw["mJ"][:, :, 1] - raw["mJ"][:, :, 0]) / 1000
    joules = block_j.sum(0)
    seconds = raw["spanNs"].sum(0, dtype=np.float64) / 1e9
    total = wall.sum(0)
    out = {
        "valid": parity.copy(),
        "hits": hits,
        "wallSum": total,
        "p95": np.percentile(wall, 95, axis=0),
        "cpuMs": cpu.mean(0) / 8,
        "peakMiB": peak.max(0) / 2**20,
        "incrementMiB": inc.max(0) / 2**20,
        "rps": 256000 / total,
        "correctPerSecond": 1000 * hits / total,
        "tokenCount": raw["tokenCount"].sum(0, dtype=np.int64),
        "forwards": raw["forwards"].sum(0, dtype=np.int64),
        "joules": joules,
        "joulesPerRequest": joules / 256,
        "joulesPerCorrect": joules / hits,
        "averageWatts": joules / seconds,
        "blockJ": block_j,
        "blockHits": block_hits,
    }
    other = recount(raw, target, parity, budget=budget)
    for k, x in out.items():
        if x.dtype.kind == "f":
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite resource statistic")
            np.testing.assert_allclose(x, other[k], rtol=1e-12, atol=1e-10, err_msg=k)
        else:
            np.testing.assert_array_equal(x, other[k], strict=True, err_msg=k)
    return out


def recount(raw, target, parity, *, budget=_budget):
    """Replay the rotation, adding integer deltas and per-request outcomes."""
    time, pred, order, target = _inputs(raw, target, parity, budget=budget)
    block_hits = np.zeros((4, 4), dtype=np.int64)
    block_j = np.zeros((4, 4))
    totals = [0] * 4
    spans = [0] * 4
    previous = 0
    for b, row in enumerate(raw["plan"]):
        for arm in row:
            start, end = map(int, raw["mJ"][b, arm])
            if start < previous or end <= start:
                raise ValueError("Inconsistent counter sequence")
            previous = end
            elapsed = int(raw["spanNs"][b, arm])
            remaining = elapsed
            for i in range(8 * b, 8 * b + 8):
                remaining -= round(time[i, arm, 0] * 1e6)
                for j, index in enumerate(order[i]):
                    block_hits[b, arm] += pred[i, arm, j] == target[i * 8 + j, index]
            if remaining < 0:
                raise ValueError("Short energy interval")
            block_j[b, arm] = (end - start) * 0.001
            totals[arm] += end - start
            spans[arm] += elapsed
    hits = np.array([sum(map(int, x)) for x in block_hits.T])
    if min(hits) == 0:
        raise ValueError("No correct answer for a reader")
    wall = time[:, :, 0]
    total = np.array([fsum(x) for x in wall.T])
    watts = np.array([mj * 1e6 / ns for mj, ns in zip(totals, spans, strict=True)])
    return {
        "valid": parity.copy(),
        "hits": hits,
        "wallSum": total,
        "p95": _percentile(wall, 0.95),
        "cpuMs": np.array([fsum(x) for x in time[:, :, 1].T]) / 256,
        "peakMiB": np.max(time[:, :, 3], axis=0) / 1048576,
        "incrementMiB": np.max(time[:, :, 2], axis=0) / 1048576,
        "rps": 256 / (total / 1000),
        "correctPerSecond": hits / (total / 1000),
        "tokenCount": np.array([sum(map(int, x)) for x in raw["tokenCount"].T]),
        "forwards": np.array([sum(map(int, x)) for x in raw["forwards"].T]),
        "joules": np.array(totals) / 1000,
        "joulesPerRequest": np.array(totals) / 256000,
        "joulesPerCorrect": np.array(totals) / (1000 * hits),
        "averageWatts": watts,
        "blockJ": block_j,
        "blockHits": block_hits,
    }
