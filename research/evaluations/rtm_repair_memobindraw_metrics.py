"""R8299. Compare permission gates alone and crossed with every action reader."""

import numpy as np


def _lead(pairs, task):
    writer = task[..., 0, 0]
    return np.stack(
        (
            pairs[..., 0] - pairs[..., 1:].max(axis=-1),
            writer - task[..., 1:, 0].max(axis=-1),
            writer - task[..., 1:].max(axis=(-2, -1)),
        ),
        axis=-1,
    )


def metrics(flags, active, direct, target, template):
    """Count correct permission pairs and their joint successes with the tool action."""
    flags, active, direct, target, template = map(
        np.asarray, (flags, active, direct, target, template)
    )
    for a, shape in ((flags, (128, 2, 2, 4)), (active, (128, 2)), (direct, (128, 11))):
        if a.shape != shape or a.dtype.kind != "b":
            raise ValueError(f"Expected boolean decisions of shape {shape}")
    if (
        target.shape != (128,)
        or target.dtype.kind not in "biu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected one binary target for each request")
    if (
        template.shape != (128,)
        or template.dtype.kind not in "iu"
        or not np.isin(template, np.arange(12)).all()
    ):
        raise ValueError("Expected template IDs 0 through 11")
    membership = (template == np.arange(12)[:, None]).astype(np.int64)
    sizes = membership.sum(axis=1)
    if not np.isin(sizes, (10, 12)).all():
        raise ValueError("Expected ten or twelve requests in each bilingual template")

    pair = flags[:, :, 1] & ~flags[:, :, 0]
    task_hits = np.empty((128, 2, 4, 12), bool)
    task_hits[..., 0] = pair & (active == target[:, None])[..., None]
    task_hits[..., 1:] = pair[..., None] & (direct == target[:, None])[:, None, None, :]
    pairs = pair.sum(axis=(0, 1), dtype=np.int64)
    task = task_hits.sum(axis=(0, 1), dtype=np.int64)
    delta = _lead(pairs, task) / 256

    # Each sampled template contributes both orders of all its requests.
    # Re-select the most successful competitor after summing the whole draw.
    draw = np.random.default_rng(829904).integers(12, size=(4096, 12))
    frequency = np.zeros((4096, 12), np.int64)
    np.add.at(frequency, (np.arange(4096)[:, None], draw), 1)
    trials = 2 * (frequency @ sizes)
    sampled_pairs = frequency @ (membership @ pair.sum(axis=1, dtype=np.int64))
    grouped_task = membership @ task_hits.sum(axis=1, dtype=np.int64).reshape(128, 48)
    sampled_task = (frequency @ grouped_task).reshape(4096, 4, 12)
    sample = _lead(sampled_pairs, sampled_task) / trials[:, None]
    interval = np.quantile(sample, (0.025, 0.975), axis=0).T
    return {
        "pairs": pairs,
        "task": task,
        "delta": delta,
        "interval": interval,
        "passes": (delta >= 0.02) & (interval[:, 0] > 0),
    }
