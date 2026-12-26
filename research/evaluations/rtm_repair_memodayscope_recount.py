"""R8569. Independent policy-pair counts and crossed bootstrap verification."""

import numpy as np


def _differences(totals):
    # A strongest direct comparison is the smallest of the eight signed
    # margins for this draw, after aggregating seeds, languages and requests.
    margins = totals[..., :1] - totals[..., 1:14]
    chosen = margins[..., [0, 1, 2, 10, 11, 12]]
    chosen[..., 2] = margins[..., 2:10].min(axis=-1)
    chosen = chosen.astype(np.float64, copy=False)
    chosen[..., 0, :] /= 3 * 8192
    chosen[..., 1, :] /= 3 * 4096
    return chosen


def _bounds(cells):
    """Explicitly form the Cartesian product of each draw's two index lists."""
    draws = np.random.default_rng(856803).integers(32, size=(4096, 2, 32))
    matrix = cells.reshape(1024, -1).astype(np.float64)
    gaps = np.empty((len(draws), 2, 2, 6))
    for start in range(0, len(draws), 128):
        block = draws[start : start + 128]
        indices = 32 * block[:, 0, :, None] + block[:, 1, None, :]
        offsets = 1024 * np.arange(len(block))[:, None, None]
        repeats = np.bincount((indices + offsets).ravel(), minlength=len(block) * 1024)
        sums = repeats.reshape(-1, 1024) @ matrix
        gaps[start : start + len(block)] = _differences(sums.reshape(-1, 2, 2, 18))

    # Select the two order statistics around each endpoint. Both are the
    # same fractional distance from their respective end of the sorted list.
    i, weight = divmod((len(gaps) - 1) * 0.025, 1)
    lo = int(i)
    hi = len(gaps) - 1 - lo
    x = np.partition(gaps, (lo, lo + 1, hi - 1, hi), axis=0)
    lower = x[lo] + weight * (x[lo + 1] - x[lo])
    upper = x[hi] - weight * (x[hi] - x[hi - 1])
    return np.stack((lower, upper), axis=-1)


def recount(pred, pairs, permutation):
    """Recover both metrics by matching each notice to its opposite policy."""
    pred, pairs, permutation = map(np.asarray, (pred, pairs, permutation))
    if (
        pred.shape != (2, 3, 18, 256, 32)
        or pairs.shape != (32, 2)
        or permutation.shape != (256,)
        or any(x.dtype != np.int64 for x in (pred, pairs, permutation))
        or set(permutation) != set(range(256))
        or (pairs[:, 0] == pairs[:, 1]).any()
        or any(x.min() < 0 or x.max() > 7 for x in (pred, pairs))
    ):
        raise ValueError("Invalid day decisions, candidates or notice permutation")

    display = {int(canonical): i for i, canonical in enumerate(permutation)}
    source = np.array([0, 1, 1, 0])[permutation % 4]
    target = pairs[:, source].T
    correct = (pred == target).transpose(3, 4, 0, 1, 2)
    # Keep order-level outcomes for paired replay and accumulate the other
    # breakdowns directly from the displayed prompts.
    cells = np.zeros((32, 32, 2, 2, 18), dtype=np.int64)
    seed_counts = np.zeros((2, 3, 2, 18), dtype=np.int64)
    policy = np.zeros((2, 2, 18), dtype=np.int64)
    language = np.zeros_like(policy)
    for key, row in display.items():
        family, within = divmod(key, 8)
        lang, role = divmod(within, 4)
        hit = correct[row]
        counts = hit.sum(axis=0)
        seed_counts[:, :, 0] += counts
        policy[:, source[row]] += counts.sum(axis=1)
        language[:, lang] += counts.sum(axis=1)
        cells[family, :, :, 0] += hit.sum(axis=2)
        if role < 2:
            # Adding two changes the policy and preserves the destination.
            both = hit & correct[display[key + 2]]
            seed_counts[:, :, 1] += both.sum(axis=0)
            cells[family, :, :, 1] += both.sum(axis=2)

    totals = cells.sum(axis=(0, 1))
    np.testing.assert_array_equal(totals, seed_counts.sum(axis=1))
    denominator = np.array([8192, 4096])[:, None]
    delta = _differences(totals)
    interval = _bounds(cells)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    return {
        "target": target,
        "rate": totals / (3 * denominator),
        "byPolicy": policy / (3 * 4096),
        "byLanguage": language / (3 * 4096),
        "bySeed": seed_counts / denominator,
        "delta": delta,
        "interval": interval,
        "passed": passed,
        "eligible": passed.reshape(2, -1).all(axis=1),
    }
