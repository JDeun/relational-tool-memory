"""R9394. Recount mixed readers using the twenty possible histories per address."""

import numpy as np
from rtm_repair_memodayconfidencepair_audit import _frequencies
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaylatentgroup_audit import _array
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal
TRIALS = 128 * 6 * 3


def _ceilings(correct, frequency):
    # Both readers receive the same action. For each true source and selected
    # side count how often we may choose between its five confidence levels.
    freq = frequency.reshape(2, 2, 5).sum(-1)
    gain = (correct[:, 0].astype(np.int64) - correct[:, 4]).reshape(2, 2, 2, 5, 16)
    fixed = gain.sum(-1).max(-1)
    best = fixed.max(-1)
    loose = gain.reshape(2, 2, 10, 16).max(-2).sum(-1)
    return np.column_stack(
        (
            (fixed * freq).sum((1, 2)),
            best @ freq.sum(1),
            loose @ freq.sum(1),
        )
    )


def _recount(scores, labels, sign, level, truth):
    hits = np.zeros((2, 13, 128, 6, 5), dtype=np.int64)
    primary = np.zeros((2, 13, 128, 16), dtype=np.int64)
    split = np.zeros((2, 13, 2, 2, 2), dtype=np.int64)
    oracle = np.zeros((2, 3), dtype=np.int64)
    for context, facts in enumerate(labels):
        # Index in order of true source, chosen source and trust level.
        pred = scores[..., context, :].reshape(2, 13, 10, 16) > 0
        correct = np.concatenate([pred == facts[:, j] for j in (0, 1)], axis=2)
        lookup = correct.sum(-1)
        frequency = np.zeros(20, dtype=np.int64)
        for address in (context, context + 16):
            actual = truth[..., address, None] < 0
            selected = sign[..., address] < 0
            key = actual * 10 + selected * 5 + level[..., address] - 4
            eq(key[..., 1], key[..., 4])
            counts = np.take(lookup, key, axis=2)
            hits += counts
            primary[..., context] += counts[..., :3].sum((-1, -2))
            frequency += np.bincount(key[..., :3].ravel(), minlength=20)
        oracle += _ceilings(correct, frequency)
        conflict = facts[:, 0] != facts[:, 1]
        for key, weight in enumerate(frequency):
            right = int(key // 10 == (key // 5) % 2)
            for different in (0, 1):
                rows = correct[:, :, key, :][..., conflict == different]
                good = rows.sum(-1)
                split[:, :, different, right, 1] += weight * good
                split[:, :, different, right, 0] += weight * (rows.shape[-1] - good)
    eq(hits[..., 1], hits[..., 4])
    eq(split[..., 1].sum((-1, -2)), hits[..., :3].sum((-1, -2, -3)))
    eq(split.sum((-1, -2, -3)), TRIALS * 512)
    if np.any(np.diff(oracle, axis=-1) < 0):
        raise ValueError("Oracle lost options as routing constraints were relaxed")
    return hits, primary, split, oracle / TRIALS


def _intervals(primary):
    rng = np.random.default_rng(939301)
    histories = _frequencies(rng, 128)
    contexts = _frequencies(rng, 16)
    gain = np.empty((2, 14))
    ci = np.empty((2, 14, 2))
    pairs = [(0, j) for j in range(13)] + [(4, 2)]
    for model, table in enumerate(primary):
        for col, (left, right) in enumerate(pairs):
            gap = table[left] - table[right]
            draws = ((histories @ gap) * contexts).sum(axis=1)
            draws.sort()
            gain[model, col] = gap.sum() / TRIALS
            ci[model, col] = [_percentile(draws, q, 40) / TRIALS for q in (1, 39)]
    return gain, ci


def check(bank, conf, truth, policy, result):
    """Verify all observed counts, crossed intervals and common-action ceilings."""
    labels = _labels(bank["index"], 938601).reshape(16, 16, 2)
    sign = _array(conf, "sign", (128, 6, 5, 32), np.int8)
    level = _array(conf, "level", sign.shape, np.int8)
    scores = _array(policy, "scores", (2, 13, 2, 5, 16, 16), np.float64)
    if (
        truth.shape != (128, 6, 32)
        or truth.dtype != np.int8
        or not np.isin(truth, (-1, 1)).all()
        or not np.isin(sign, (-1, 1)).all()
        or not np.isin(level, range(4, 9)).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid source, trust level or score")
    hits, primary, split, ceiling = _recount(scores, labels, sign, level, truth)
    eq(_array(result, "hits", hits.shape, np.int64), hits)
    eq(_array(result, "split", split.shape, np.int64), split)
    gain, ci = _intervals(primary)
    if np.any(gain[:, 4] > ceiling[:, 0]):
        raise ValueError("Observed decisions exceed the fixed-direction upper bound")
    for key, target in (("gain", gain), ("ci", ci), ("ceiling", ceiling)):
        actual = _array(result, key, target.shape, np.float64)
        np.testing.assert_allclose(
            actual, target, atol=1e-10, rtol=0, equal_nan=False, err_msg=key
        )
