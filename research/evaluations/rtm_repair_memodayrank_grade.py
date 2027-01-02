"""R8575. Delivery ranking with a ninth direct reader and three new contrasts."""

import numpy as np
import rtm_repair_memodayscope_grade as scope
import rtm_repair_memodayscope_recount as audit

METRICS = scope.METRICS
SEED = 857503


def _inputs(pred, pairs, permutation):
    pred, pairs, permutation = map(np.asarray, (pred, pairs, permutation))
    if (
        pred.shape != (2, 3, 22, 256, 32)
        or pairs.shape != (32, 2)
        or permutation.shape != (256,)
        or any(x.dtype != np.int64 for x in (pred, pairs, permutation))
        or not np.array_equal(np.sort(permutation), np.arange(256))
        or (pairs[:, 0] == pairs[:, 1]).any()
        or any(x.min() < 0 or x.max() > 7 for x in (pred, pairs))
    ):
        raise ValueError(
            "Expected 22 valid day paths, distinct candidates and a permutation"
        )
    return pred, pairs, permutation


def _draw_totals(cells, seed=SEED):
    """The first row is the observed total. All other rows use paired resamples."""
    draw = np.random.default_rng(seed).integers(32, size=(4096, 2, 32))
    rows = cells.reshape(-1, 1024).astype(np.float64)
    totals = np.empty((4097, len(rows)))
    totals[0] = rows.sum(axis=1)
    for start in range(0, 4096, 128):
        block = draw[start : start + 128]
        weights = np.eye(32)[block].sum(axis=2)
        outer = weights[:, 0, :, None] * weights[:, 1, None, :]
        totals[start + 1 : start + 129] = outer.reshape(128, 1024) @ rows.T
    return totals.reshape(-1, 2, 2, 22)


def grade(pred, pairs, permutation, *, seed=SEED):
    """Score individual decisions and policy reversals with the destination fixed."""
    pred, pairs, perm = _inputs(pred, pairs, permutation)
    source = ((perm // 2) ^ perm) % 2
    target = pairs.T[source]
    canonical = (pred == target).take(perm.argsort(), axis=3)
    aligned = canonical.reshape(2, 3, 22, 32, 2, 2, 2, 32)
    matched = aligned.all(axis=5)
    cells = np.stack((aligned.sum(axis=(4, 5, 6)), matched.sum(axis=(4, 5))), axis=2)
    totals = _draw_totals(cells.sum(axis=1), seed)
    old = scope._gaps(totals)
    added = (totals[..., :1] - totals[..., 18:21]) / (3 * scope._DENOM)
    # Direct arm 19 competes with the old eight only after pooling each draw.
    old[..., 2] = np.minimum(old[..., 2], added[..., 1])
    gaps = np.concatenate((old, added), axis=-1)
    interval = np.moveaxis(np.quantile(gaps[1:], (0.025, 0.975), axis=0), 0, -1)
    passed = (gaps[0] >= 0.02) & (interval[..., 0] > 0)
    overall = aligned.sum(axis=(1, 3, 4, 7))
    policy = np.stack(
        (
            overall[..., 0, 0] + overall[..., 1, 1],
            overall[..., 0, 1] + overall[..., 1, 0],
        ),
        axis=1,
    )
    return {
        "target": target,
        "rate": totals[0] / (3 * scope._DENOM),
        "byPolicy": policy / (3 * 4096),
        "byLanguage": aligned.mean(axis=(1, 3, 5, 6, 7)).swapaxes(1, 2),
        "bySeed": cells.sum(axis=(-1, -2)) / scope._DENOM,
        "delta": gaps[0].copy(),
        "interval": interval,
        "passed": passed,
        "eligible": passed.all(axis=(1, 2)),
    }


def _replay_gaps(totals):
    """Rebuild the old comparisons and the last three from raw hit counts."""
    projected = totals[..., :14].copy()
    projected[..., 3] = np.maximum(projected[..., 3], totals[..., 19])
    original = audit._differences(projected)
    projected[..., 11:14] = totals[..., 18:21]
    return np.concatenate((original, audit._differences(projected)[..., 3:]), axis=-1)


def recount(pred, pairs, permutation, *, seed=SEED):
    """Independently join displayed rows and resample explicit family/order cells."""
    pred, pairs, perm = _inputs(pred, pairs, permutation)
    display = np.empty_like(perm)
    display[perm] = np.arange(256)
    source = np.array([0, 1, 1, 0])[perm % 4]
    target = pairs[:, source].T
    hits = pred == target
    # Keep just one member of every pair after looking up the opposite policy.
    paired = hits & hits.take(display[perm ^ 2], axis=3)
    paired[..., perm % 4 >= 2, :] = False
    by_seed = np.stack((hits.sum((3, 4)), paired.sum((3, 4))), axis=2)
    cells = np.empty((32, 32, 2, 2, 22))
    for metric, success in enumerate((hits, paired)):
        for family in range(32):
            count = success[..., perm // 8 == family, :].sum(axis=(1, 3))
            cells[family, :, :, metric] = count.transpose(2, 0, 1)
    counts = by_seed.sum(axis=1)
    np.testing.assert_array_equal(counts, cells.sum(axis=(0, 1)))
    delta = _replay_gaps(counts)
    rng = np.random.default_rng(seed)
    samples = np.empty((4096, 2, 2, 9))
    for block in np.split(samples, 16):
        draw = rng.integers(32, size=(len(block), 2, 32))
        ids = draw[:, 0, :, None] * 32 + draw[:, 1, None, :]
        hist = np.stack([np.bincount(x.ravel(), minlength=1024) for x in ids])
        pooled = hist @ cells.reshape(1024, -1)
        block[:] = _replay_gaps(pooled.reshape(-1, 2, 2, 22))
    interval = np.percentile(samples, [2.5, 97.5], axis=0).transpose(1, 2, 3, 0)
    passed = np.logical_and(delta >= 0.02, interval[..., 0] > 0)

    def rates(indices):
        return np.stack(
            [hits[..., indices == x, :].mean((1, 3, 4)) for x in (0, 1)], axis=1
        )

    n = np.array([8192, 4096])[:, None]
    return {
        "target": target,
        "rate": counts / (3 * n),
        "byPolicy": rates(source),
        "byLanguage": rates((perm % 8) >= 4),
        "bySeed": by_seed / n,
        "delta": delta,
        "interval": interval,
        "passed": passed,
        "eligible": passed.reshape(2, -1).all(axis=1),
    }
