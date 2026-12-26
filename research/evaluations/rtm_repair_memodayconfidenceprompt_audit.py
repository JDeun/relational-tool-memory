"""R9378. Reconcile single-request costs and context-paired throughput ratios."""

import numpy as np
from rtm_repair_memodaylatentgroup_audit import _array
from rtm_repair_memodayreadcost_verify import _percentile


def _ratios(hits, wall):
    if (hits <= 0).any():
        raise ValueError("Undefined throughput ratio for a zero-correct sample")
    # Each arm contributes its own total time, including incorrect answers.
    rate = hits / (wall / 1e9)
    return rate[..., :2, None] / rate[..., None, :]


def _paired(correct, elapsed):
    # Four adjacent questions share a context and must travel together.
    hits = correct.reshape(16, 4, 8).sum(1)
    wall = elapsed.reshape(16, 4, 8).sum(1)
    rng = np.random.default_rng(937701)
    draws = rng.integers(16, size=(4096, 16))
    freq = np.stack([np.bincount(row, minlength=16) for row in draws])
    ordered = np.sort(_ratios(freq @ hits, freq @ wall), axis=0)
    bounds = np.stack([_percentile(ordered, q, 40) for q in (1, 39)], axis=-1)
    return _ratios(hits.sum(0), wall.sum(0)), bounds


def check(raw, ref, labels, result):
    """Check one model's measured predictions, latency, resources and ratios."""
    ns = _array(raw, "ns", (64, 8, 3), np.int64)
    scores = _array(raw, "scores", (64, 8), np.float32)
    tokens = _array(raw, "tokens", (64, 8, 3), np.int64)
    if ref.shape != scores.shape or ref.dtype != np.float64:
        raise ValueError("Invalid reference score layout")
    if labels.shape != (64,) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected one binary target per question")
    wall, cpu, peak = np.moveaxis(ns, -1, 0)
    if (wall <= 0).any() or (cpu <= 0).any() or (peak < 0).any():
        raise ValueError("Invalid wall time, CPU time or peak allocation")
    if (tokens <= 0).any() or (tokens[..., 1] > tokens[..., 2]).any():
        raise ValueError("Invalid token counts")

    pred = scores > 0
    valid = (
        np.isfinite(scores).all()
        and np.isfinite(ref).all()
        and np.max(np.abs(scores - ref)) <= 0.001
        and np.array_equal(pred, ref > 0)
    )
    np.testing.assert_array_equal(result["valid"], np.asarray(valid), strict=True)
    correct = pred == labels[:, None]
    ratio, bounds = _paired(correct, wall)
    total_ms = wall.sum(0) / 1e6
    hits = correct.sum(0)
    mean = np.column_stack(
        (
            hits,
            total_ms / len(wall),
            _percentile(np.sort(wall, axis=0), 19, 20) / 1e6,
            cpu.mean(0) / 1e6,
            peak.max(0) / 2**20,
            total_ms / hits,
            tokens.sum(0),
        )
    )
    for key, expected in (("mean", mean), ("ratio", ratio), ("bounds", bounds)):
        actual = _array(result, key, expected.shape, np.float64)
        np.testing.assert_allclose(
            actual, expected, atol=1e-10, rtol=1e-12, equal_nan=False, err_msg=key
        )
