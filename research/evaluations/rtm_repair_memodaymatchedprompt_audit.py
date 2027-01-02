"""R9382. Audit matched prompt costs and throughput for seven measured arms."""

import numpy as np
from rtm_repair_memodayconfidenceprompt_audit import _ratios
from rtm_repair_memodaylatentgroup_audit import _array
from rtm_repair_memodayreadcost_verify import _percentile


def check(raw, ref, labels, result):
    """Recount correct replies and compare paired costs for one backbone."""
    ns = _array(raw, "ns", (64, 7, 3), np.int64)
    tokens = _array(raw, "tokens", ns.shape, np.int64)
    scores = _array(raw, "scores", (64, 7), np.float32)
    if ref.shape != scores.shape or ref.dtype != np.float64:
        raise ValueError("Invalid reference score layout")
    if labels.shape != (64,) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected one binary target per question")
    if (ns[..., :2] <= 0).any() or (ns[..., 2] < 0).any():
        raise ValueError("Invalid elapsed time, CPU time or peak allocation")
    if (tokens <= 0).any() or (tokens[..., 1] > tokens[..., 2]).any():
        raise ValueError("Invalid row or token counts")
    # All three conditional implementations must process the same inputs.
    for arm in (1, 2):
        np.testing.assert_array_equal(tokens[:, arm], tokens[:, 0])

    pred = scores > 0
    valid = (
        np.isfinite(scores).all()
        and np.isfinite(ref).all()
        and np.max(np.abs(scores - ref)) <= 0.001
        and np.array_equal(pred, ref > 0)
    )
    np.testing.assert_array_equal(result["valid"], np.asarray(valid), strict=True)
    wall, cpu, peak = np.moveaxis(ns, -1, 0)
    hits = (pred == labels[:, None]).reshape(16, 4, 7).sum(1)
    elapsed = wall.reshape(16, 4, 7).sum(1)
    correct = hits.sum(0)
    ratio = _ratios(correct, elapsed.sum(0))

    # The four questions in a context receive one common draw weight.
    draws = np.random.default_rng(938101).integers(16, size=(4096, 16))
    freq = np.stack([np.bincount(row, minlength=16) for row in draws])
    ordered = np.sort(_ratios(freq @ hits, freq @ elapsed), axis=0)
    bounds = np.stack([_percentile(ordered, q, 40) for q in (1, 39)], axis=-1)
    total_ms = elapsed.sum(0) / 1e6
    mean = np.column_stack(
        (
            correct,
            total_ms / len(wall),
            _percentile(np.sort(wall, axis=0), 19, 20) / 1e6,
            cpu.sum(0) / (len(cpu) * 1e6),
            peak.max(0) / 2**20,
            total_ms / correct,
            tokens.sum(0),
        )
    )
    for key, expected in (("mean", mean), ("ratio", ratio), ("bounds", bounds)):
        actual = _array(result, key, expected.shape, np.float64)
        np.testing.assert_allclose(
            actual, expected, atol=1e-10, rtol=1e-12, equal_nan=False, err_msg=key
        )
