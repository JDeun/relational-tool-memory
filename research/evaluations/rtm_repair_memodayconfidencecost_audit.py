"""Audit confidence-dependent readers against frozen scores and paired clocks."""

import numpy as np
from rtm_repair_memodaylatentgroup_audit import _array
from rtm_repair_memodayreadcost_verify import _percentile

GRID = (24, 6, 3, 11)
SCORES = (*GRID, 2, 16, 16)


def _ratios(correct, elapsed):
    # For each implementation, divide its correct answers per second by
    # every arm's rate, using totals across all calls in a paired draw.
    seconds = elapsed.astype(np.float64) / 1e9
    rate = correct / seconds
    return rate[..., [0, 10], None] / rate[..., None, :]


def _paired(gold, wall):
    # Keep all worlds, phases and arms of a sampled history together.
    hits = gold.sum((1, 2))
    time = wall.sum((1, 2))
    if (hits <= 0).any() or (time <= 0).any():
        raise ValueError("Undefined paired throughput ratio")
    rng = np.random.default_rng(937301)
    draws = rng.integers(24, size=(4096, 24))
    freq = np.stack([np.bincount(row, minlength=24) for row in draws])
    ordered = np.sort(_ratios(freq @ hits, freq @ time), axis=0)
    limits = np.stack([_percentile(ordered, q, 40) for q in (1, 39)], axis=-1)
    return _ratios(hits.sum(0), time.sum(0)), limits


def check(raw, ref, gold, result):
    """Rebuild a single backbone's six resource metrics and throughput ratios."""
    ns = _array(raw, "ns", (*GRID, 3), np.int64)
    order = _array(raw, "order", GRID, np.int8)
    scores = _array(raw, "scores", SCORES, np.float32)
    if np.any(np.sort(order, axis=-1) != np.arange(11)):
        raise ValueError("Each timed round must visit every arm once")
    if (
        ref.shape != SCORES
        or ref.dtype != np.float64
        or gold.shape != GRID
        or gold.dtype != np.int64
        or not np.isfinite(ref).all()
        or (gold < 0).any()
        or (gold > 512).any()
    ):
        raise ValueError("Invalid frozen scores or correct counts")

    wall, cpu, peak = np.moveaxis(ns, -1, 0)
    valid = (
        (wall > 0).all()
        and (cpu > 0).all()
        and (peak >= 0).all()
        and np.isfinite(scores).all()
        and np.array_equal(scores > 0, ref > 0)
        and np.max(np.abs(scores - ref)) <= 1e-4
    )
    ratio, bounds = _paired(gold, wall)
    calls = wall.reshape(-1, 11)
    total = calls.sum(0)
    correct = gold.reshape(-1, 11).sum(0)
    mean = np.column_stack(
        (
            correct / len(calls),
            total / (len(calls) * 1e6),
            _percentile(np.sort(calls, axis=0), 19, 20) / 1e6,
            cpu.reshape(-1, 11).sum(0) / (len(calls) * 1e6),
            peak.reshape(-1, 11).max(0) / 2**20,
            total / (correct * 1e3),
        )
    )
    for key, expected in (("mean", mean), ("ratio", ratio), ("bounds", bounds)):
        actual = _array(result, key, expected.shape, np.float64)
        np.testing.assert_allclose(
            actual, expected, atol=1e-10, rtol=1e-12, equal_nan=False, err_msg=key
        )
    np.testing.assert_array_equal(result["valid"], valid, strict=True)
