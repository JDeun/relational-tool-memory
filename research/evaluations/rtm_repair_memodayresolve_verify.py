"""R9569. Reconstruct all five trust rules from the eight ordered DP replies."""

import numpy as np
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def reconstruct(old, probability, sites, copies, replies):
    """Match each site's replies chronologically, counting departures from the prior."""
    n = len(old)
    if (
        old.shape != (n, 32)
        or not np.isin(old, (-1, 1)).all()
        or probability.shape != (n, 2, 2, 4, 32)
        or not ((0 <= probability) & (probability <= 1)).all()
        or sites.shape != (n, 2, 2, 4, 8)
        or sites.dtype.kind not in "iu"
        or sites.min() < 0
        or sites.max() >= 32
        or copies.shape != sites.shape
        or not np.isin(copies, (0, 1)).all()
        or replies.shape != sites.shape
        or not np.isin(replies, (-1, 1)).all()
    ):
        raise ValueError("Invalid prior, posterior or DP transcript")
    prior = np.broadcast_to(old[:, None, None, None, :], probability.shape)
    rows = np.arange(n * 16)
    seen = np.zeros((n * 16, 32), np.int8)
    conflicts = np.zeros_like(seen)
    last = prior.reshape(-1, 32).copy()
    for step in range(8):
        at = (rows, sites[..., step].ravel())
        eq(seen[at], copies[..., step].ravel())
        last[at] = replies[..., step].ravel()
        conflicts[at] += last[at] != prior.reshape(-1, 32)[at]
        seen[at] += 1
    # Classes start at 0, 1 and 3 for zero, one and two observations.
    group = (seen * (seen + 1) // 2 + conflicts).reshape(prior.shape)
    p = np.where(prior == 1, 1 - probability, probability)
    ticks = np.stack(
        [
            4 + 4 * np.sign(p - 0.5),
            np.rint(8 * p),
            4 + 4 * prior,
            np.full_like(prior, 4),
            4 + 4 * last.reshape(prior.shape),
        ]
    ).astype(np.intp)
    return ticks, group


def stale_counts(predictions, labels, truth, ticks, groups):
    """Sum each model's successes by history and independently by evidence class."""
    n = len(truth)
    eq(predictions.shape, (2, 10, 9, 16, 16))
    eq(labels.shape, (16, 16, 2))
    eq(truth.shape, (n, 2, 32))
    eq(ticks.shape, (5, n, 2, 2, 32))
    eq(groups.shape, (n, 2, 2, 32))
    if not np.isfinite(predictions).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Invalid sealed scores or truth")
    context = np.zeros((2, 5, 2, 5, n, 16))
    totals = np.zeros((2, 5, 2, 5, 6), np.int64)
    count = np.zeros((2, 6), np.int64)
    for regime in range(2):
        classes = groups[:, regime].ravel()
        count[regime] = np.bincount(classes, minlength=6)
        for i, arm in enumerate((0, 3, 4, 5, 6)):
            for model in range(2):
                answer = predictions[model, arm] > 0
                hits = (answer[..., None] == labels).sum(axis=2)
                values = hits[
                    ticks[:, :, regime], np.arange(32) % 16, (truth < 0).astype(int)
                ]
                paired = values.reshape(5, n, 2, 2, 16).sum((2, 3)) / 2
                context[model, i, regime] = paired
                for policy in range(5):
                    totals[model, i, regime, policy] = np.bincount(
                        classes, weights=values[policy].ravel(), minlength=6
                    )
    eq(totals.sum(-1), 2 * context.sum((-1, -2)))
    eq(count.sum(-1), np.full(2, n * 64))
    return context, totals, count


def primary_bounds(context):
    """Apply each resampled history and context multiplicity to the paired difference."""
    rng = np.random.default_rng(946101)

    def counts(size):
        indices = rng.integers(size, size=(4096, size))
        return np.stack([np.bincount(row, minlength=size) for row in indices]).astype(
            float
        )

    n = context.shape[-2]
    h, c = counts(n), counts(16)
    delta = context[:, :, 0, 0] - context[:, :, 0, 1]
    samples = ((h @ delta) * c).sum(-1) / n
    return np.moveaxis(np.percentile(samples, (2.5, 97.5), axis=-1), 0, -1)


def decision(gain, bounds, hooks, restored):
    eq(hooks.shape, (2,))
    return (
        (gain[:, :, 0, 1] >= 1)
        & (bounds[..., 0] > 0)
        & (gain[:, :, 1, 1] >= -1)
        & hooks[:, None]
        & restored
    )


def report():
    import rtm_repair_memodayresolve_policy as m

    panel, raw, sealed, controls = map(m.w.read, (9550, 9551, 9557, 9559))
    rules, result = m.read(9567), m.read(9568)
    labels = _labels(panel["index"], 955001).reshape(16, 16, 2)
    eq(raw["old"].shape, (512, 32))
    dp = [raw[k][..., 4, :] for k in ("prob", "site", "copy", "reply")]
    ticks, groups = reconstruct(raw["old"], *dp)
    eq(rules["ticks"], ticks)
    eq(rules["groups"], groups)
    # Since scores depend only on the site and the tick, equal ticks for each
    # phase pair imply identical per-item answers, including neutral ties.
    for a in [*dp, ticks, groups]:
        eq(a[..., :2, :], a[..., 2:, :])
    eq(result["restored"], np.asarray(True))
    context, totals, count = stale_counts(
        sealed["scores"], labels, raw["truth"], ticks[..., 1, :], groups[..., 1, :]
    )
    eq(result["context"], context)
    eq(result["groupSum"], totals)
    eq(result["groupN"], count)
    means = context.mean(-2).sum(-1)
    gain = means[..., :1] - means
    eq(result["mean"], means)
    eq(result["gain"], gain)
    bounds = primary_bounds(context)
    eq(result["ci"].shape, (*gain.shape, 2))
    np.testing.assert_allclose(result["ci"][:, :, 0, 1], bounds, atol=1e-10, rtol=0)
    improved = decision(gain, bounds, controls["hooks"], result["restored"])
    eq(result["improved"], improved)
    return {
        "run": 9569,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9550, 9551, 9557, 9559, 9567, 9568)],
        "layout": "DP transcript and phase replay, five rules, all stale histories and group totals, independent hard versus rounded paired intervals and adoption masks.",
    }, {"reproduced": np.asarray(True), "improved": improved}


if __name__ == "__main__":
    import rtm_repair_memodayresolve_policy as m

    m.io.save(m.file(9569, "verify"), *report())
