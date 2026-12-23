"""R9370. Recount held-out decisions and cross paired histories with contexts."""

import numpy as np
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaylatentgroup_audit import _array

eq = np.testing.assert_array_equal


def _counts(scores, labels, sign, level, truth):
    hits = np.zeros((2, 14, 128, 6, 5), dtype=np.int64)
    primary = np.zeros((2, 14, 128, 16), dtype=np.int64)
    for context in range(16):
        # Count the 16 answers once per chosen side, trust and actual side.
        predictions = scores[..., context, :, None] > 0
        correct = (predictions == labels[context]).sum(axis=-2)
        table = correct.reshape(2, 14, 20)
        for offset in (0, 16):
            address = offset + context
            neighbor = offset + (context + 1) % 16
            selected = (sign[..., address] < 0).astype(np.int8)
            actual = (truth[..., None, address] < 0).astype(np.int8)
            base = 10 * selected + actual
            keys = base + 2 * (level[..., address] - 4)
            rotated = base + 2 * (level[..., neighbor] - 4)
            # Identical lookup keys imply identical scores, even before thresholding.
            eq(keys[..., 1], keys[..., 4])
            eq(rotated[..., 1], rotated[..., 4])
            counts = np.take(table, keys, axis=-1)
            counts[:, 11] = np.take(table[:, 0], rotated, axis=-1)
            hits += counts
            primary[..., context] += counts[..., :3].sum(axis=(-1, -2))
    return hits, primary


def _frequencies(rng, width):
    draws = rng.integers(width, size=(4096, width))
    return np.stack([np.bincount(row, minlength=width) for row in draws])


def _paired(primary):
    rng = np.random.default_rng(936901)
    histories = _frequencies(rng, 128)
    contexts = _frequencies(rng, 16)
    gain = np.empty((2, 14), dtype=np.float64)
    bounds = np.empty((2, 14, 2), dtype=np.float64)
    # Contexts contribute sums to a 512-answer trial, not an average per item.
    trials = 128 * 6 * 3
    for model, arm in np.ndindex(2, 14):
        delta = primary[model, 0] - primary[model, arm]
        gain[model, arm] = delta.sum() / trials
        draws = ((histories @ delta) * contexts).sum(axis=1)
        bounds[model, arm] = np.percentile(draws, [2.5, 97.5]) / trials
    return gain, bounds


def check(bank, confidence, truth, policy, score):
    """Verify raw counts, score reversal and paired primary gains for both models."""
    labels = _labels(bank["index"], 936501).reshape(16, 16, 2)
    sign = _array(confidence, "sign", (128, 6, 5, 32), np.int8)
    level = _array(confidence, "level", sign.shape, np.int8)
    if (
        truth.shape != (128, 6, 32)
        or truth.dtype != np.int8
        or not np.isin(truth, (-1, 1)).all()
        or not np.isin(sign, (-1, 1)).all()
        or level.min() < 4
        or level.max() > 8
    ):
        raise ValueError("Invalid source signs or trust levels")
    eq(sign[:, :, 1], sign[:, :, 4])
    eq(level[:, :, 1], level[:, :, 4])
    scores = _array(policy, "scores", (2, 14, 2, 5, 16, 16), np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite reader scores")
    eq(scores[:, 11], scores[:, 0])
    hits, primary = _counts(scores, labels, sign, level, truth)
    eq(hits[..., 1], hits[..., 4])
    eq(_array(score, "hits", hits.shape, np.int64), hits)
    gain, ci = _paired(primary)
    for key, expected in (("gain", gain), ("ci", ci)):
        actual = _array(score, key, expected.shape, np.float64)
        np.testing.assert_allclose(
            actual, expected, rtol=0, atol=1e-10, equal_nan=False
        )
